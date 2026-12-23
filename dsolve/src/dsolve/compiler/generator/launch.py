# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The generated dense classes' launches on the plan site: each covered run's work over
what the structural prepare made (`setup.Setup`), as a `plan.buffers.Launch`.

    Work(setup, nodes, loop) -> the launch of the run `nodes`, prepared with `setup`
        reads, writes   the plan buffers its nodes read and write (`buffers.touched`)
        private         those it keeps in the class's own state (the factors' rows,
                        the products, the direct blocks folded into the sums) or reads
                        from there (the pivots a later run reads as the class holds
                        them), less those it binds in the registry's shape, and those
                        it binds in another shape (`keeps`, `bound`)
        held            the tensors it binds in the registry shape. A fixed reader
                        uses that tensor when its layout, dtype and device match, or
                        at its operand precision where it is private to launches
                        built for it (`plan_site._capture_storage`)
        operands        the class's operand precision of each buffer it published
                        narrower (`operand`): every launch of the class reads it so
        capturable      under `launch.device_scalars`, where no stage reads the host
        reads_host      a stage reads back to the host (the cost, the pivots' flag,
                        the stop's magnitude), but under `launch.device_scalars` or
                        on a Sample's run (`sample`: it reads nothing back): its
                        loop numbers then stay 0-d fp64 tensors of the device
                        (`plan.torch.Numbers`' device law), a failed pivot zeros what
                        it fed by a device select
        workspace       0: every buffer it holds is registered at prepare
        refreshes       the class's writer of what it makes of input values
                        (`owned.Refresh`), the plan site's to run at a solve's start;
                        `reads` leaves out the inputs its stages read through it alone
        snapshot        where its registration keeps the snapshot of an input given
                        on a device (`storage.snapshot`, as decided: the plan site's)
        release()       the structural prepare and the stages' closures dropped,
                        and every tensor they hold with them
        statistics(node, landmarks)
                        `Implementation.statistics` of the class: the landmark
                        statistics of the factors its Linearize `node` folds
                        (`statistics`), made at the first request
    declared(setup, nodes) -> its `private` before anything is made, from the shapes
                        its stages bind (the class's admission: the plan site
                        refuses a crossing there, and checks the launch's against it)
        __call__(bufs, env)
                        its nodes' stages in their order, a loop number read and
                        written as the torch evaluators do (`plan.torch.Numbers`)

A stage's buffers are made when its run is prepared, through the class's registry
(`Setup.own`, `Setup.table`, `Buffers.scratch`): a launch makes no tensor but the fp32
copies of the inputs a kernel declares fp32 (`fold.inputs32`, converted at each launch)
and the row tables the evaluators' context keeps (`ExecutionContext.rows`). Where a
torch stage binds a new tensor to a plan buffer, this one binds its own registered
buffer, written in place at each launch: the values are the same, the storage is held
from prepare.

The member-major copies (`storage.member_major`) are written at the start of each solve
that loads their sources (`refreshes`, R4), not at a linearization: their rate is the
sources'. A source the class reads through them alone (`Refresh.releases`) is not in
`reads`, and the plan need not hold it.

The stop's largest magnitude is reduced as int64 bits (`bits_max`): a fp64 torch max
compares in fp64, 57 us at 113,568 rows against 14.5 us for the same values read as
integers (measured on the GPU the class's recorded defaults come from). The magnitudes
are >= 0, so their order is their bits' order. A NaN of either sign stays a NaN: its
sign is cleared first, and a positive NaN's bits exceed every number's. The value is
the same, bit for bit. Under the device law the fields' largest fold on the device by
`trust_region.nan_max`, as on the host.
"""

from __future__ import annotations

import functools
import math
from dataclasses import replace

import numpy as np
import torch

from dsolve.compiler.plan import nodes as N
from dsolve.compiler.plan.buffers import Lifetime, freeze, frozen_fact, named, touched
from dsolve.compiler.plan.torch import Numbers, against
from dsolve.compiler.plan.trace import traced
from dsolve.errors import Refusal, Refused
from dsolve.ir import types
from dsolve.ir.nodes import where, native
from dsolve.solver import trust_region as TR
from dsolve.solver.lm import SCALAR_REG

from . import destination
from dsolve.compiler.generator import merit as G
from . import kernels as K
from dsolve.compiler.generator import local, phase, general as ragged, regular, steps
from . import stages as gen_stages
from .setup import HOST, label
from .setup import live as _live
from .tables import columns as reduced_columns

_MAGNITUDE = 0x7FFFFFFFFFFFFFFF


def bits_max(x, held=None):
    """The largest free fp64 magnitude in `x`, keeping a NaN of either sign."""
    bits = x.view(torch.int64) & _MAGNITUDE
    if held is not None:
        bits.masked_fill_(held, 0)
    return bits.amax().view(torch.float64)


class Work:
    """One covered run's launch (module docstring)."""

    workspace = 0

    def __init__(self, setup, nodes, loop):
        self.setup, self.loop, self.runs = setup, loop, []
        opt = setup.choices
        setup.buffers.device_scalars |= opt.launch.device_scalars
        law = opt.launch.device_scalars
        self.capturable = law  # (no stage branches on the host then)
        self.reads_host = not law and not all(isinstance(n, N.Sample) for n in nodes)
        self.ops = TR.torch_ops() if law else TR.HOST
        # (what a later stage runs inside each window of the linearization)
        self.window = []
        self.operand_dtypes = setup.env.once((setup.owner, "operand dtypes"), dict)
        self.operands = self.operand_dtypes  # (`buffers.Launch`)
        self.kept, self.published = set(), {}
        self.reads, self.writes = frozenset(), frozenset()
        direct = []  # (what each stage reads of the registry itself)
        for node in nodes:
            r, w = touched(node)
            r = set(r) - _unread(setup, node)
            self.reads, self.writes = self.reads | r, self.writes | set(w)
            direct.append(set() if _represents(setup, node) else r)
            stage = _STAGES[type(node)]
            # (the launch's own buffers: named apart from the structural prepare's)
            setup.at = f"launch.{type(node).__name__.lower()}{len(setup.launched)}."
            setup.launched.append(node)
            self.runs.append(stage(self, node))
        self.private = frozenset(self.kept - self.published.keys())
        self.held = self.published.keys()
        writer = setup.writer
        self.refreshes = () if writer is None else (writer,)
        if writer is not None:  # (what a stage reads of the sources from the registry)
            self.reads -= writer.represented - set().union(*direct)

    @property
    def snapshot(self) -> str:
        return self.setup.choices.storage.snapshot

    def __capture_children__(self) -> dict:
        """The prepared callables, their setup, and the ports they publish."""
        return dict(
            setup=self.setup,
            runs=self.runs,
            window=self.window,
            published=self.published,
        )

    def keeps(self, *fields) -> None:
        """The buffers `fields` name passed in the class's own state."""
        self.kept.update(named(fields, []))

    def bound(self, b, tensor) -> None:
        """`b` bound to `tensor`: kept apart where its shape is not the registry's. A
        narrower dtype is the class's operand precision when the registry widens it."""
        spec = self.setup.buffers.specs[b]
        if tuple(tensor.shape) == spec.shape:
            self.published[b] = tensor
            if self.capturable and tensor.dtype != getattr(torch, spec.dtype):
                self.operand_dtypes[b] = tensor.dtype
        else:
            self.kept.add(b)

    def operand(self, b, bufs):
        """Read the registry value in the precision this class published."""
        value = bufs[b]
        return value.to(self.operand_dtypes[b]) if b in self.operand_dtypes else value

    def kernel(self, fn, grid, **args) -> None:
        """`fn` on `grid` (`Compiled.__call__`)."""
        for name in fn.scalar_tables:
            value = args[name]
            if value.is_contiguous():
                args[name] = value.float()
        fn(grid, **args)

    def inputs(self, gathers, fixed, bufs, env, stored=(), live=None):
        """The input arguments of a fold, back-substitution or merit kernel: each
        gathered input with its stride and rows, each fixed and stored one with its
        rows (`live`: the names the kernel reads, None all)."""
        setup, fold = self.setup, self.setup.choices.fold
        args, writer = {}, setup.writer
        released = frozenset() if writer is None else writer.represented
        for i, g in enumerate(gathers):
            K.bind_grid(args, i, g)
            if live is None or f"S{i}" in live:
                # (a repacked input keeps its stride: its width, held or released)
                args[f"S{i}"] = (
                    math.prod(setup.buffers.specs[g.buffer].shape[1:])
                    if g.buffer in setup.repack
                    else bufs[g.buffer].stride(0)
                )
            if g.buffer in released or (live is not None and f"V{i}" not in live):
                continue
            args[f"V{i}"] = bufs[g.buffer]
            if fold.inputs32 and not native(getattr(g.buffer.port, "field", None)):
                args[f"V{i}"] = args[f"V{i}"].float()
                if f"S{i}" in args:
                    args[f"S{i}"] = args[f"V{i}"].stride(0)
            if live is None or f"I{i}" in live:  # (in 32 bits: the prepare's table)
                narrow = self.setup.rows32
                args[f"I{i}"] = narrow[g.path] if fold.index32 else env.rows(g.path)
        for i, g in enumerate(fixed or ()):
            if live is not None and f"F{i}" not in live:
                continue
            args[f"F{i}"] = bufs[g.buffer]
            # (a class-read flag needs no per-observation table)
            if live is None or f"FI{i}" in live:
                args[f"FI{i}"] = env.rows(g.path)
        for i, g in enumerate(stored):
            if live is not None and f"H{i}" not in live:
                continue
            args[f"H{i}"] = self.operand(g.buffer, bufs)
            # (a class-read hoist needs no per-observation table)
            if live is None or f"HI{i}" in live:
                args[f"HI{i}"] = env.rows(g.path)
        return args

    def __call__(self, bufs, env) -> None:
        numbers = Numbers(bufs, self.loop, self.ops)
        for run in self.runs:
            run(numbers, env)

    def statistics(self, node, landmarks):
        return statistics(self, node, landmarks)

    def release(self) -> None:
        self.setup, self.runs, self.window, self.refreshes = None, [], [], ()
        self.published.clear()  # (the tensors `held` maps)


def _represents(setup, node) -> bool:
    """Whether `node`'s stage reads the class's sources through its representations
    alone: an owner fold, the owned back-substitution and merit (`owned.repacks`)."""
    if isinstance(node, N.Linearize):
        return node.eliminate is not None
    return isinstance(node, (N.Backsub, N.Evaluate)) and node not in setup.apart


def _unread(setup, node) -> set:
    """The data inputs a refresh gathers and its expression does not read (its active
    gathers, `Setup.refresh`): not its launch's reads. Every shaped input is held
    anyway (`PlanStages.allocate`): only a released source's holding depends on it."""
    if not isinstance(node, N.Refresh):
        return set()
    read = {g.buffer for _, g, _ in setup.made[node][1]}
    data = {g.buffer for g in node.gathers if isinstance(g.buffer.port, N.DataRows)}
    return data - read


def _life(setup, b):
    return setup.buffers.specs[b].lifetime


def _first(a, *keys):
    """The value of the first of `keys` that `a` holds (None: none)."""
    return next((a[k] for k in keys if k in a), None)


def _inverse(memo, perm):
    """Each row's position in the member order `perm`, frozen in prepare's `memo` (a
    bijection)."""
    order = np.empty_like(perm)
    order[perm] = np.arange(len(perm))
    return freeze(memo, order)


def _layout(env, field, step, own) -> tuple:
    """(its first column, its components) of a field's step a retraction reads: its
    rows' own (`own`: an eliminated field, a row-form stage's), else its free
    components of the reduced step."""
    return (
        (0, tuple(range(types.tangent(field.type))))
        if own
        else env.spans(step.port)[field]
    )


def _pivot_min(flags):
    """Reduce the binary pivot flags in tiles, then across the tile minima."""
    stride, count = 256, flags.numel()
    # The native fp64 scalar minimum splits across blocks at 256 values per
    # thread (512 threads). At that size use its existing parallel reduction.
    if count <= stride or count >= 512 * 256:
        return flags.min()
    # Extend each tile by the remainder. The last tile ends at the last pivot,
    # and overlapping a flag leaves its minimum unchanged.
    width = stride + count % stride
    return flags.unfold(0, width, stride).amin(dim=1).min()


def _failed(bufs, ok, x) -> None:
    """`x` zeroed unless `ok`: by a host branch, or on the device law by a select (a
    product would keep a NaN: NaN times zero is NaN)."""
    if bufs.device:
        x.masked_fill_(~ok, 0.0)
    elif not ok:
        x.zero_()


def linearize(work, node):
    """A window
    of the eliminated rows at a time (`plan.windows`: one without a budget): the
    fold of its observations into its pivot rows and the class sums, its pivots'
    inverse, the fold's sums merged where the walk shares their storage, its class
    walk (`contract`: the cross rows are a window's). Merge completed chunks
    before reusing their sums, or merge all classes at assembly."""
    if node.eliminate is None:
        from dsolve.compiler.generator.camera_factors import linearize as retained

        return retained(work, node)
    setup, opt = work.setup, work.setup.choices
    a = setup.data[node.pivots]
    n, d, windows = a["n"], a["d"], a["windows"]
    dtype = str(a["own"].dtype).removeprefix("torch.")
    life = _life(setup, node.scale)
    pivot = ("class schur" if opt.schur.point_products else "inverse",)
    if opt.schur.compose:
        pivot = ("linearize",)
    scale = setup.own("Scale", (n, d), pivot, pivot, dtype, life, phase=())
    work.keeps(node.rows)
    work.bound(node.pivots, a["P"])
    if node.scale is not None:
        work.bound(node.scale, scale)
    original = node
    node = setup.paired(node)
    if node is not original:
        work.keeps(original.direct)
    for f in a["factors"]:
        k = f["k"]
        if "direct" not in f:
            if node is original:
                work.keeps(node.direct[k])
        elif node.direct[k] is not None:
            work.bound(node.direct[k], f["direct"])
    if node.stages:  # (a row-form stage's ports, `local`)
        local.bind(work, node, a)
    # (a source's member order, by which `owned.Refresh` writes its copy: a held
    # one's on the device, gathered by; a released one's inverse in int32 (each row's
    # position, `repacks` admitted it), scattered by as its rows are uploaded, on the
    # host under `tables.host`)
    released = frozenset() if setup.writer is None else setup.writer.releases
    for i, (key, (_, perm, *_, order)) in enumerate(setup.major.items()):
        if perm is None or key in setup.perms or key in setup.orders:
            continue
        if key[1].port.field in setup.env.checked_inputs.sources:
            continue  # Refresh.span writes directly by the inverse form.
        if key[1] not in released:
            setup.perms[key] = setup.table(f"perm{i}", perm, ("member major",))
        else:  # (one inverse an order, shared by every source placed in it)
            if order is None:  # (an array's: a form's came with it, `permutation`)
                inverse = functools.partial(_inverse, setup.memo)
                order = frozen_fact(setup.memo, "inverse", perm, inverse)
            at = (f"order{i}", order, ("member major",), "int32")
            host = setup.choices.tables.host  # (a form: `Refresh` reads forms)
            setup.orders[key] = setup.table(*at, host=host, forms=True)

    def run(bufs, env):
        several = len(windows.windows) > 1
        # (a window clears the cross entries it holds, not the whole buffer)
        # (the cross rows: a class's one sized buffer, `windowed.declaration`)
        cross = several and windows.declaration.sized[0].name
        held = (lambda w: windows.extent(cross, w)) if several else None
        phase.initialize(work, a)
        a["mu"].fill_(bufs[node.damping])
        take, B, ok = env.first_outer(node), opt.fold.block, []
        if node.stages:
            local.take(a, take)
        if take and not bufs.bufs.fixed(node.scale):
            bufs[node.scale] = scale
        diagonal = work.operand(node.scale, bufs)

        def body(w):
            # (a fold that adds into the cross rows, or the lanes a class pads to,
            # which the walk reads and the record assumes zero: `windowed`)
            if several or a.get("shared_cross") or "E" in a["clear"]:
                a["E"][: None if held is None else held(w)].zero_()
            if a.get("window_ok") is not None:
                a["window_ok"].fill_(1)
            if opt.schur.compose:
                fold(work, node, a, a["factors"][0], bufs, env, w, (diagonal, take))
            else:
                for f in a["factors"]:
                    fold(work, node, a, f, bufs, env, w)
            ok.append(pivot_window(work, a, w, bufs, diagonal, take, B))
            if a.get("flush") and w.index in a["flush"]:
                for chunk in a["flush"][w.index]:
                    _merge_sums(work, a, chunk)

        windows.each(body)
        if take:
            bufs[node.scale] = diagonal
        if node.stages:
            local.publish(node, a, bufs)
            if take:  # (this run alone takes: a later reader reads the references)
                local.take(a, False)
        bufs[node.pivots] = a["P"]
        solved, o = a["product"].solved, bufs.ops
        bufs[solved] = functools.reduce(o.land, ok, o.nonzero(bufs[solved]))
        if env.committed_cost_live:
            cost = o.total(bufs.number(f["cost"].sum()) for f in a["factors"])
            bufs[node.cost] += 0.5 * cost

    # (the stored route: its products with the linearization)
    return ragged.reduce(work, a, run) if opt.schur.products == "destination" else run


def pivot_window(work, a, w, bufs, diagonal, take, B):
    """Consume the completed Own/E rows and return this window's verdict.
    When direct and Schur sums share storage, publish the direct terms before
    the first product. Normalized products depend on P independently of the
    verdict. Keep the stock window mask on any materialized inverse.
    """
    rows, F, inv = slice(w.first, w.last), a["F"], a["inv"]
    args = dict(Own=a["own"][rows], P=a["P"][rows], OK=a["ok"][rows])
    args |= dict(F=None if F is None else F[rows])
    args |= dict(Inv=None if inv is None else inv[..., rows])
    args |= dict(Scale=diagonal[rows], Mu=a["mu"], B=B, TAKE=take)
    args |= dict(N=w.last - w.first, E=a["E"], NormE=a.get("NormE"))
    args |= dict(W=a["W"], M=a["width"])
    if "praw" in a:  # (the stage's: an unstaged pivot as before)
        args["PRaw"] = a["praw"][rows]

    def verdict():
        window_ok = a.get("window_ok")
        flag = _pivot_min(a["ok"][rows]) if window_ok is None else window_ok
        valid = bufs.ops.nonzero(bufs.number(flag))
        if F is not None or inv is not None:
            # (the window's rows: its verdict is theirs alone, not every window's)
            _failed(bufs, valid, F[rows] if inv is None else inv[..., rows])
        return valid

    fused = a["inverse"] is None
    if not fused:
        work.kernel(a["inverse"], ((w.last - w.first + B - 1) // B,), **args)
        valid = verdict()
    if a.get("sums_shared"):
        (f,) = [f for f in a["factors"] if f["shared"]]
        merge(work, a, f["shared"])
        a["schur_S"].zero_()
        a["schur_V"].zero_()
    for part in work.window:
        if fused:
            part(w, args)
        else:
            part(w)
    return verdict() if fused else valid


def fold(work, node, a, f, bufs, env, w, point=None):
    """One factor's fold kernels over the window `w` (an owner fold: one program an
    owner tile, the window's a range of them)."""
    setup, k = work.setup, f["k"]
    opt, owner = setup.choices, f.get("owner")
    part = slice(None)
    if owner is not None:
        part = slice(int(f["tile_at"][w.index]), int(f["tile_at"][w.index + 1]))
    write_cost = env.committed_cost_live or f["keep_cost"]
    # (its elimination's record, `Setup.typed`)
    record = f["opts"]["precision"] if "opts" in f else opt.operation(f"linearize:{k}")
    if not point and write_cost and record.partial == "f32":
        f["cost"][part].zero_()
    stored = node.stored[k] if opt.fold.hoists else ()
    live = _live(f["fns"], opt)
    args = work.inputs(node.gathers[k], node.fixed[k], bufs, env, stored, live)
    if "pad" in f:
        B = setup.rows(f["pad"], "observation", len(traced(f["f"]).rows), f["f"])
        grid = None if owner is not None else (len(f["tile"]),)
    else:
        B = opt.fold.observation_block or opt.fold.block
        grid = ((f["n"] + B - 1) // B,)
    if owner is not None:
        grid = (part.stop - part.start,)
        args |= owner.get("reads") or {}
        if "bases" in a:
            args |= {k: v[w.index] for k, v in a["bases"].items()}
        args |= dict(
            OwnerObs=owner["obs"],
            OwnerClass=owner["signatures"],
            OwnerBound=owner["bound"],
        )
        args |= dict(Tile=owner["tile"][part], Rows=owner["rows"])
    else:
        args |= dict(Tile=f.get("tile"), Rows=f.get("rows"))
    # (the walk's sums where the fold holds its own, else the class's)
    sums = {k: a[k] for k in ("S", "raw", "diag")} | f["shared"]
    args |= dict(N=f["n"], L=a["n"], W=a["W"], B=B, Cost=f["cost"][part])
    args |= dict(Own=a["own"], WRITE_COST=write_cost)
    args |= dict(E=a["E"], Lane=f["lane"], Place=f["place"], EAt=a.get("EAt"))
    args |= dict(EN=a.get("EN"), R=a.get("R"), DCol=f.get("dcol"), G=a.get("G"))
    args |= dict(Col=f.get("col"), Direct=f.get("direct"))
    args |= dict(S=sums["S"], Raw=sums["raw"], Diag=sums["diag"])
    if "destination" in f:
        args |= f["destination"]
    if node.stages:
        args |= local.arguments(node, a, f, bufs)
    args |= f["scope"]  # (its own class-local addresses, `Setup.sums`)
    args |= regular.displaced(f.get("read_kinds"))
    if point:
        diagonal, take = point
        args.update(
            P=a["P"],
            Scale=diagonal,
            Mu=a["mu"],
            OK=a["ok"],
            WindowOK=a.get("window_ok"),
            RecoverRefused=a.get("recover_refused"),
            TAKE=take,
            ProductS=a["schur_S"],
            ProductV=a["schur_V"],
            ProductCol=a["scope"]["Col"],
        )
        if "prior_places" in f:
            prior = a["factors"][1]
            offset = len(traced(f["f"]).ins)
            reads = work.inputs(node.gathers[1], (), bufs, env, live=prior["names"])
            args.update(
                {name[0] + str(offset + int(name[1:])): v for name, v in reads.items()}
            )
            args.update(
                PriorPlaces=f["prior_places"],
                PriorS=a["S"],
                PriorRaw=a["raw"],
                PriorDiag=a["diag"],
                GlobalR=a["R"],
                PriorCost=prior["cost"],
                WRITE_PRIOR_COST=env.committed_cost_live or prior["keep_cost"],
            )
    # (a window none of the factor's owners lie in launches nothing)
    if point and "split" in f:
        split_base = 0
        if not f["keep_cost"]:
            args["Cost"] = f["cost"]
        for fn, (route, ranges) in zip(f["fns"], f["split"], strict=True):
            work.kernel(fn, route, Ranges=ranges, SplitBase=split_base, **args)
            split_base += route[0] * route[1]
    else:
        for fn in f["fns"] if grid[0] or owner is None else ():
            work.kernel(fn, grid, **args)
    if "direct" in f and node.direct[k] is not None:
        bufs[node.direct[k]] = f["direct"]


def merge(work, a, parts, combined=False, target=None, chunk=None):
    """Class-local sums `parts` added into the reduced system by their merge kernel."""
    keys = tuple(k for k in parts if k != "S")
    if chunk:
        parts = {k: v[chunk[1]] for k, v in parts.items()}
    size = parts["S"].numel()
    args = {p: v for k in keys for p, v in ((k, a[k]), ("Part_" + k, parts[k]))}
    args |= dict(S=a["S"], PartS=parts["S"], Col=a["col"], N=size, R=a["R"])
    args |= a["dest"]  # (a block-sparse system's addresses, `destination`)
    if target:
        args |= target
    if chunk:
        destination.chunk(args, chunk[0])
    if combined:
        args["SchurS"] = a["schur_S"]
    fn = (
        a["merged"]
        if combined
        else a["merges"][keys, "f" + str(parts["S"].element_size() * 8)]
    )
    work.kernel(fn, ((size + 127) // 128,), B=128, Q=parts["S"].shape[-1], **args)
    if chunk:
        for v in parts.values():
            v.zero_()


def contract(work, node):
    """The class walk: an eliminated class's Schur products into the reduced system,
    a window's tiles at a time inside the linearization's windows (`linearize`: the
    walk reads the window's cross rows)."""
    setup, opt = work.setup, work.setup.choices
    a = setup.data[node.pivots]
    published = isinstance(node.out[0].port, N.ReducedProduct)
    values = (
        a["S"],
        a.get("G"),
        *(a["before"] if "before" in a else (a["diag"], a["raw"])),
    )
    contribution = phase.describe(work, node, values)
    work.keeps(node.rows, node.pivots, () if published else node.out)
    if published:
        values = (
            a["S"],
            a["G"],
            *(a["before"] if "before" in a else (a["diag"], a["raw"])),
        )
        for b, value in zip(node.out, values, strict=True):
            work.bound(b, value)

    def publish(bufs, env):
        if contribution is not None:
            contribution.publish()
        if published:
            for b, value in zip(node.out, values, strict=True):
                bufs[b] = value

    if opt.schur.products == "destination":  # (contracted with the linearization)
        return publish
    cols, classes = min(opt.schur.column_tile, a["pad"]), len(a["col"])

    def launched(tiles, programs):
        grid = (tiles, (a["pad"] // cols) ** 2) if cols else (tiles,)
        if a["output_tile"]:
            T = a["pad"] // a["output_tile"]
            grid = (tiles, T, T)
        if opt.schur.rows_outer and opt.schur.ranges and a["output_tile"]:
            grid = grid[1:] + grid[:1]
        return (programs,) if "live" in a else grid

    scaled = None
    if (
        not (opt.schur.point_products or opt.schur.compose)
        and opt.schur.lean
        and opt.schur.scaled_rows
    ):  # (its rows' inverse pivots)
        rows, dtype = a["n"], str(a["P"].dtype).removeprefix("torch.")
        scaled = (
            (a["walk"][2],) * 2
            if a.get("walk")
            else (
                setup.own("PSraw", (rows,), HOST, HOST, dtype),
                setup.own("PS", (rows,), ("class schur",), HOST, "float32"),
            )
        )

    def walk(w, pivot=None):
        rows, i = slice(w.first, w.last), w.index
        tiles = slice(int(a["tile_at"][i]), int(a["tile_at"][i + 1]))
        live, count, at = a.get("live"), a.get("ECount"), a.get("EAt")
        if scaled is not None:
            raw, ps = scaled
            pivots = a["P"].view(-1, 3)[:, 0]
            if a["rows"] is None:  # ordered classes, identity gather
                raw[rows].copy_(pivots[rows])
            else:
                torch.index_select(pivots, 0, a["rows"][rows], out=raw[rows])
            ps[rows].copy_(raw[rows].add_(SCALAR_REG).reciprocal_())
        if live is not None:
            live = live[3 * int(a["live_at"][i]) : 3 * int(a["live_at"][i + 1])]
        if count is not None:  # (a window's lanes a class)
            count = count[i * classes : (i + 1) * classes]
        if "EWalk" in a:
            at = a["EWalk"][tiles]
        args = dict(E=_first(a, "NormE", "E"), Inv=a["inv"], P=a["P"], Rows=a["rows"])
        args |= dict(PS=None if scaled is None else scaled[1], Tile=a["tile"][tiles])
        args |= dict(
            Col=a["col"],
            N=a["n"],
            R=a["R"],
            B=a["schur_B"],
            ClassPad=a["W"],
            TilePad=a["W"],
        )
        args |= dict(S=_first(a, "schur_S", "S"))
        args |= dict(V=_first(a, "schur_V", "V"), EOff=a.get("EOff"))
        args |= dict(ECount=count, EAt=at, Live=live)
        args |= dict(EBase=a.get("WBase")) | regular.displaced(a.get("walk_kinds"))
        args |= a["scope"]  # (the class-local addresses, `Setup.sums`)
        grid = launched(tiles.stop - tiles.start, 0 if live is None else len(live) // 3)
        if pivot is not None:
            args = pivot | args
            grid = (tiles.stop - tiles.start,)
        work.kernel(a["class"], grid, **args)

    if not opt.schur.compose:
        work.window.append(walk)

    if "G" not in a:
        return publish

    def part(bufs, env):  # (the part of an assembly another implementation runs)
        _merge_sums(work, a)
        torch.add(a["raw"], a["V"], out=a["G"])
        if "lift" in a:
            a["diag"].add_(a["lift"][:, 0])
            a["raw"].add_(a["lift"][:, 1])
        publish(bufs, env)

    return part


def assemble(work, node):
    """A class's assembly (`merged`, the stored route's), after the direct blocks other
    runs wrote, of a factor that eliminates nothing, are added to the sums its own
    elimination kept: the system, the gradient and the diagonal before the clamp, as
    the torch stage adds them (`plan.torch._collect`)."""
    setup = work.setup
    if phase.complete(node):
        return phase.assemble(work, node)
    first = setup.assembled(node)[0]
    a, others = setup.data[first], setup.made[node]
    local = tuple(
        p for p in node.products if not isinstance(p[0].port, N.ReducedProduct)
    )
    work.keeps(local, tuple(b for b in node.direct if b not in dict(others)))
    stored = setup.choices.schur.products == "destination"
    # (every other elimination's part, its class's or another's, before the clamp,
    # in the order of the products, `Setup.parts`)
    parts = tuple(setup.parts(node, first))
    finish = ragged.assemble(work, node, a) if stored else merged(work, node, a, parts)
    owner = phase.system(setup, node)
    finalize = finish

    def finish(bufs, env):
        owner.finish()
        finalize(bufs, env)

    gradients = (a["G"], a["before"][1]) if stored else (a["raw"],)
    S, diagonal = a["S"], a["before"][0] if stored else a["diag"]

    # (on the stored route: added into the first's system, gradient and pair)
    def run(bufs, env):
        for values, ports in parts if stored else ():
            sources = values or tuple(bufs[b] for b in ports)
            for target, source in zip((S, a["G"], *a["before"]), sources, strict=True):
                target.add_(source)
        # (the diagonal read back from the system: a block that names a column
        # twice adds its four entries there, ONE coalesced sum)
        for b, destination in others:
            destination.add((S, gradients[0], diagonal, gradients[-1]), bufs[b])
        finish(bufs, env)

    return run if others or (stored and parts) else finish


def _merge_sums(work, a, chunk=None):
    """The class sums merged into the elimination's system, gradient and diagonal."""
    if chunk is None and a.get("flush"):
        return
    if "merged" in a:
        (direct,) = [f["shared"] for f in a["factors"] if f["shared"]]
        merge(work, a, direct | dict(V=a["schur_V"]), combined=True)
        return
    for f in a["factors"]:
        if f["shared"] and not a.get("sums_shared"):
            merge(work, a, f["shared"], target=f.get("merge"), chunk=chunk)
    if "schur_S" in a:
        merge(work, a, dict(S=a["schur_S"], V=a["schur_V"]), chunk=chunk)


def merged(work, node, a, parts=()):
    """The class sums merged, the other eliminations' `parts` added (`assemble`), then
    the reduced system, its gradient and diagonal."""
    setup = work.setup
    R = a["R"]
    diagonal = setup.own("Diagonal", (R,), HOST, HOST, life=_life(setup, node.diagonal))
    gradient = setup.own("Gradient", (R,), HOST, HOST, life=_life(setup, node.gradient))
    for b, t in (
        (node.diagonal, diagonal),
        (node.raw, a["raw"]),
        (node.system, a["S"]),
    ):
        work.bound(b, t)
    work.bound(node.gradient, gradient)

    def run(bufs, env):
        _merge_sums(work, a)
        sources = [v or tuple(bufs[b] for b in ports) for v, ports in parts]
        for system, _, diag, _ in sources:
            a["S"].add_(system)
            a["diag"].add_(diag)
        if "lift" in a:  # (a stage's: what its passes took, `local`)
            a["diag"].add_(a["lift"][:, 0])
        torch.clamp_min(a["diag"], 0.0, out=diagonal)
        torch.add(a["raw"], a["V"], out=gradient)
        for _, g, _, raw in sources:
            gradient.add_(g)
            a["raw"].add_(raw)
        if "lift" in a:  # (the system's gradient is the reduced rows' alone)
            a["raw"].add_(a["lift"][:, 1])
        bufs[node.diagonal], bufs[node.raw] = diagonal, a["raw"]
        bufs[node.system], bufs[node.gradient] = a["S"], gradient

    return run


def backsub(work, node):
    """The owner's step dl = -(q + E dx)/h and its model decrease, E dx recomputed
    from the members with the linearization's own inputs (`Setup.backsub`). Every
    owner tile at once, under a budget too: it reads no cross row and holds no window
    buffer."""
    setup, opt = work.setup, work.setup.choices
    if node.stages:
        return staged(work, node)
    if opt.schur.products == "destination":
        return ragged.backsub(work, node)
    a, lin = setup.data[node.pivots], setup.linearizations[node.pivots]
    lin = setup.paired(lin)
    chain, model, solved = setup.made[node]
    shape = setup.buffers.specs[node.out].shape
    dl = setup.own(
        "DL", shape, HOST, ("owned backsub",), life=_life(setup, node.out), phase=()
    )
    work.keeps(node.rows, node.pivots)  # (recomputed, and read as the class holds them)
    # (the rows reduced again: the stage's held components and first diagonals)
    work.reads |= {*lin.stage_masks, *lin.references}
    work.bound(node.out, dl)

    def run(bufs, env):
        solved.fill_(bufs[node.solved])
        step = bufs[node.step].float() if opt.backsub.step32 else bufs[node.step]
        if setup.partial.get(node.pivots):
            dl.zero_()
        for x, fn, columns in chain:
            owner, k = setup.owners[x["f"]], x["k"]
            stored = lin.stored[k] if opt.fold.hoists else ()
            live = _live((fn,), opt)
            args = work.inputs(lin.gathers[k], lin.fixed[k], bufs, env, stored, live)
            args |= owner.get("reads") or {}
            args |= dict(
                OwnerObs=owner["obs"],
                OwnerClass=owner["signatures"],
                OwnerBound=owner["bound"],
            )
            args |= dict(Tile=owner["tile"], Rows=owner["rows"], B=owner["block"])
            args |= dict(N=x["n"], L=a["n"], W=a["W"], P=a["P"], Own=a["own"])
            args |= dict(DX=step, BCol=columns, DL=dl, Model=model, Solved=solved)
            if lin.stages:  # (the rows reduced again, as the fold did)
                args |= local.arguments(lin, a, x, bufs)
            args |= regular.displaced(x.get("read_kinds"))
            work.kernel(fn, (len(owner["tile"]),), **args)
        bufs[node.out] = dl
        bufs[node.decrease] += 0.5 * bufs.number(model.sum())

    return run


def staged(work, node):
    """A row-form stage's Backsub (`plan.local.backsub`'s): a kernel a factor over the
    records its fold wrote (`local.recover`), its field's step and its share of the
    model decrease, a failed scalar clearing `solved` (a device select under the
    device law). It reads the plan's ports alone, whichever implementation folded."""
    setup, env = work.setup, work.setup.env
    (stage, *after), B = node.stages, setup.choices.fold.block
    field, pivot = stage.field, node.steps[0].port.field
    shape, made, reader = setup.buffers.specs[node.out].shape, [], ("stage backsub",)
    # (a row no observation owns keeps the allocation's 0, as the reference's)
    out = setup.own("SDL", shape, HOST, reader, life=_life(setup, node.out))
    work.bound(node.out, out)
    for k, rec in enumerate(node.rows):
        at = {x.at.field: x.at.path for x in traced(rec.port.factor).ins}
        later = [(s, x) for s, x in zip(node.steps[1:], after) if x.field in at]
        cols = None
        if rec.port.cols:  # (the reduced step at the factor's retained columns)
            cols = reduced_columns(env, rec.port, node.step.port)
            cols = setup.table(f"{k}.SCol", cols, reader)
        n, _, width = setup.buffers.specs[rec].shape
        fn = setup.built(
            "stage backsub",
            local.recover,
            stage.free,
            types.tangent(field.type),
            width,
            0 if cols is None else cols.shape[1],
            types.tangent(pivot.type),
            [(x.free, types.tangent(x.field.type)) for _, x in later],
            "*i32" if cols is not None and cols.dtype == torch.int32 else "*i64",
        )
        sums = setup.own(f"SSums{k}", (2, n), HOST, reader)
        made.append((fn, rec, cols, at, later, sums))

    def run(bufs, env):
        o, parts = bufs.ops, []
        for fn, rec, cols, at, later, sums in made:
            n = sums.shape[1]
            args = dict(
                Rec=bufs[rec], Col=cols, DX=None if cols is None else bufs[node.step]
            )
            args |= dict(PS=bufs[node.steps[0]], PRow=env.rows(at[pivot]), Out=out)
            args |= dict(ORow=env.rows(at[field]), Sums=sums, N=n, B=B)
            for j, (s, x) in enumerate(later):
                args |= {f"LS{j}": bufs[s], f"LRow{j}": env.rows(at[x.field])}
            if n:
                work.kernel(fn, ((n + B - 1) // B,), **args)
            parts.append(sums.sum(1))
        parts = torch.stack(parts)
        parts = parts.unbind(0) if bufs.device else parts.tolist()  # (one host read)
        failed = o.gt(o.total(x[1] for x in parts), 0.0)
        ok = o.land(o.nonzero(bufs[node.solved]), o.lnot(failed))
        bufs[node.solved] = ok  # (held in the flag's dtype: `ok` is the predicate)
        _failed(bufs, ok, out)
        bufs[node.out] = out
        bufs[node.decrease] += 0.5 * o.total(x[0] for x in parts)

    return run


def merit(work, node):
    """The merit of the candidate, a kernel a factor over its owner tables."""
    setup, opt = work.setup, work.setup.choices
    if not G.owned(setup, node):
        return G.merit(work, node)
    kernels = setup.made[node]
    node = setup.paired(node)
    if kernels is None:  # (over another's elimination: refused by the plan site)
        work.keeps(*setup.apart[node])

        def apart(bufs, env):
            why = "the class's merit over another implementation's elimination"
            raise RuntimeError(f"{setup.owner}: {why} is refused (buffers.crossing)")

        return apart
    target = setup.own("Cost", (1,), ("owned merit",), ("owned merit",))

    def run(bufs, env):
        target.fill_(bufs[node.merit])
        for k, (fn, kinds, tabs) in enumerate(kernels):
            f = node.factors[k]
            owner = setup.owners[f]
            stored = node.stored[k] if opt.fold.hoists else ()
            live = _live((fn,), opt)
            args = work.inputs(node.gathers[k], node.fixed[k], bufs, env, stored, live)
            args |= dict(Tile=owner["tile"], Rows=owner["rows"], B=owner["block"])
            args |= dict(
                OwnerObs=owner["obs"],
                OwnerClass=owner["signatures"],
                OwnerBound=owner["bound"],
            )
            args |= dict(Cost=target, N=env.size(f.space), **tabs)
            args |= regular.displaced(kinds)
            work.kernel(fn, (len(owner["tile"]),), **args)
        bufs[node.merit] = bufs.number(target)

    return run


def statistics(work, node, landmarks):
    """The landmark statistics of the factors the Linearize `node` folds, by the class
    (`Implementation.statistics`): a kernel a factor on the pivot, built as its fold is
    (`K.observation` under the fold's own options, those its back-substitution
    recomputes the rows with: the same reads, the same casts, validity, weight and loss,
    the fold's compile options), its normal products replaced by the row's sums at its
    eliminated row (`plan.torch.statistics`' terms). Under the owner fold a program owns
    its lanes: their sums are registers over the member walk, added at the tail. Else a
    lane is an observation and each sum an atomic add at its row, as the fold's own
    pivot sums. Made at the first request: its IR, text and module then
    (`Setup.compile`: the backend builds the binary at the first launch), and refused by
    name then where the class builds none: a landmark its Linearize does not eliminate
    (a retained depth), a row-form stage. An eliminated field has no held row
    (`ir.analysis.support.eliminable`): none is masked."""
    setup, opt = work.setup, work.setup.choices
    a, e, made = setup.data[node.pivots], node.eliminate, []
    for k, f in enumerate(node.factors):
        other = [x for _, x, *_ in against(node, k)[3] if x in landmarks and x is not e]
        why = "it folds the factor's rows through a row-form stage" * bool(node.stages)
        if other:
            why = f"its Linearize eliminates {label(e)}, and the class computes the "
            why += f"statistics of the rows it eliminates, not {label(other[0])}'s"
        if why:
            change = "run its Linearize on torch (Hints.use), or solve without "
            at = (f"solve statistics of {where(f)}", setup.owner, why)
            raise Refused([Refusal("not_built", *at, change + "statistics")])
    node = setup.paired(node)
    for x in a["factors"] if e in landmarks else ():
        f, opts = x["f"], x.get("back_opts") or setup.fold_options(node, x, ())
        own, opts = opts.get("owner"), dict(opts, pad=None)
        if own is not None:  # (the owner walk: no cross column, each sum added)
            opts["owner"] = replace(own, stable=(), ignored=(), plain=False)
        observes = any(m for _, y, m, _ in against(node, x["k"])[3] if y is e)
        fn = setup.observation(
            "statistics", node, x, (), x["mine"], statistics=observes, **opts
        )
        made.append((x, fn, own and setup.owners[x["f"]]))

    def run(sums, bufs, env, held):
        # (unreachable: the plan refuses a hold on a field it eliminates, "a landmark
        # is eliminated, never held", before any implementation is prepared)
        assert e not in held, "a held row of an eliminated field"
        for x, fn, owner in made:
            k, B = x["k"], opt.fold.block
            stored = node.stored[k] if opt.fold.hoists else ()
            live = _live((fn,), opt)
            args = work.inputs(node.gathers[k], None, bufs, env, stored, live)
            grid = ((x["n"] + B - 1) // B,)
            if owner:
                args |= owner.get("reads") or {}
                args |= dict(
                    OwnerObs=owner["obs"],
                    OwnerClass=owner["signatures"],
                    OwnerBound=owner["bound"],
                )
                args |= dict(Tile=owner["tile"], Rows=owner["rows"])
                args |= regular.displaced(x.get("read_kinds"))
                grid, B = (len(owner["tile"]),), owner["block"]
            args |= dict(N=x["n"], L=a["n"], B=B, Lane=x["lane"], Stat=sums[e])
            work.kernel(fn, grid, **args)

    return run


def refresh(work, node):
    """A derived map's values at its destination rows (`stages.refresh_ir`)."""
    setup, b = work.setup, node.out.buffer
    fn, reads, dest, _, memo, strides = setup.made[node]
    f32 = setup.choices.operation("refresh").dtype("Out") == "f32"
    shape = (setup.env.size(b.port.space), len(b.port.nodes))
    dtype = "float32" if f32 else "float64"
    spec = ("Out", shape, HOST, ("refresh",), dtype, _life(setup, b))
    out = setup.env.once(("refresh", b, dtype), functools.partial(setup.own, *spec))
    work.bound(b, out)
    if memo:  # (one a buffer: every Refresh writing it, `stages.Memo`, registered)
        kernel, same, words, launched = memo
        own = lambda name, n: setup.own(
            name, (n,), ("refresh",), ("refresh",), "int32", Lifetime.PHASE
        )
        made = lambda: gen_stages.Memo(kernel, own("Skip", 1), own("Last", words))
        memo = setup.env.once(("refresh memo", b, dtype), made)
        # (a dry launch builds no kernel: `fn` is its parameter names, `Setup.built`)
        dry = isinstance(setup.kernels, frozenset)
        text = fn if dry else fn.text
        memo.admit(
            (out, dest, text, *same, *strides.values(), *(r for _, _, r in reads))
        )
        memo = memo if launched else None  # (made at every size, launched where
        # the Refresh compares: `stages.compares`)

    def run(bufs, env):
        args = {}
        for i, g, rows in reads:
            t = bufs[g.buffer]
            args |= {f"V{i}": t, f"I{i}": rows, f"S{i}": t.stride(0)}
        if memo:
            on = [args[f"V{i}"] for i in same]
            args["Skip"] = memo(node, work.kernel, on, out, env.first_outer(node))
        B = gen_stages.REFRESH_BLOCK
        grid = ((strides["N"] + B - 1) // B,)
        work.kernel(fn, grid, Out=out, Dest=dest, B=B, **strides, **args)
        bufs[b] = out

    return run


def damp(work, node):
    """The fused symmetric damping: S = (H + H^T)/2 + diag(D)."""
    setup = work.setup
    fn, land, mu = setup.made[node]
    R = len(land)
    S = setup.own("S", (R, R), HOST, ("damp",), holds=node.out[0])
    D = setup.own("D", (R,), HOST, ("damp",), holds=node.out[1])
    scale = setup.own("Scale", (R,), ("damp",), HOST, holds=node.scale)
    work.bound(node.out[0], S)
    work.bound(node.out[1], D)
    work.bound(node.scale, scale)

    def run(bufs, env):
        diag = bufs[node.diagonal]
        if env.first_outer(node):
            scale.copy_(diag)
            bufs[node.scale] = scale
        mu.fill_(bufs[node.damping])
        args = dict(H=bufs[node.system], Diag=diag, Scale=bufs[node.scale], Mu=mu)
        args |= dict(Land=land, S=S, D=D, N=len(diag), B=128)
        work.kernel(fn, ((S.numel() + 127) // 128,), **args)
        bufs[node.out[0]], bufs[node.out[1]] = S, D

    return run


def stop(work, node):
    """Each field's stopping increments, their largest magnitude into the stop's
    number under each phase's masks (`steps.stopping`)."""
    setup, opt = work.setup, work.setup.choices
    env, kernels, block = setup.env, [], opt.fold.block
    under = [(node.masks, node.out)]
    if node.closing is not None:
        under.append((node.before, node.closing))
    unmasked, retained = {}, len(node.masks) - len(node.stages)
    for i, b in enumerate(node.values):
        f, layout = b.port.field, None
        n, nt = env.size(f.space), types.tangent(f.type)
        if i < retained:  # (retained: the raw gradient at its free components)
            first, comps = env.spans(node.raw.port)[f]
            source, mask = node.raw, node.masks[i]
        elif i < len(node.masks):  # (a row-form stage: its rows' own, some held)
            first, comps, layout = 0, None, (1, 0)
            source, mask = node.gradients[i - retained], node.masks[i]
        else:  # (eliminated: its pivots' gradient column, every component free)
            first, comps, mask, j = 0, None, None, i - len(node.masks)
            source = node.raws[j] if node.raws else None  # (under a stage: unreduced)
            source, layout = (
                (node.pivots[j], None) if source is None else (source, (2, 1))
            )
        if mask is not None and node.closing is not None:
            unmasked[b] = setup.table(
                f"all_free{i}", np.zeros((n, nt), dtype=bool), ("stop",), "bool"
            )
        box = env.box(f) or (None, None)
        sides = tuple(None if x is None else tuple(x.shape) for x in box)
        precision = opt.operation(
            "stop_retained" if mask is not None else "stop_eliminated"
        )
        # A phase entry can read the preceding phase's windowed pivot.
        # Advertise this kernel's input even when its writer has another
        # setup. Adoption still requires every reader and writer to agree.
        if mask is None and layout is None and setup.budget is not None:
            if precision.dtype("G") == "f32":
                work.operands = {**work.operands, source: torch.float32}
        if layout is not None:  # (a stage's fp64 port, `local`: G as it is stored)
            precision = replace(
                precision, storage=tuple(x for x in precision.storage if x[0] != "G")
            )
        inc = setup.scratch(f"inc{i}", (n, nt), "stop", f)
        fn = setup.built(
            "stop",
            steps.stopping,
            f,
            f"gen_stop_{label(f)}",
            comps,
            sides,
            precision,
            layout,
            mask is not None,
        )
        kernels.append((fn, b, n, source, first, mask, inc, box))

    def run(bufs, env):
        outs, worst = [], []
        for i, (fn, b, n, source, first, mask, inc, box) in enumerate(kernels):
            if n:
                gradient = work.operand(source, bufs)
                args = dict(X=bufs[b], G=gradient, Inc=inc, N=n, F=first, B=block)
                args |= dict(Lo=box[0], Hi=box[1])
                if mask is not None:
                    args["M"] = unmasked[b] if b in unmasked else bufs[mask]
                work.kernel(fn, ((n + block - 1) // block,), **args)
                # The single-mask kernel already cleared holds. Eliminated fields
                # are free under both masks and share their maximum as well.
                largest = None if b in unmasked else bits_max(inc)
                for masks, out in under:
                    v = largest
                    if v is None:
                        v = bits_max(inc, bufs[masks[i]] if i < len(masks) else None)
                    outs.append(out)
                    worst.append(v)
        if worst and not bufs.device:
            worst = torch.stack(worst).tolist()  # (one host read)
        for out, v in zip(outs, worst, strict=True):
            bufs[out] = TR.nan_max(bufs[out], v, bufs.ops)

    return run


def retract(work, node):
    """A field's candidate rows by its own chart, its two norms' shares per row, into
    the plan's candidate buffer (`steps.retraction`)."""
    setup, env = work.setup, work.setup.env
    n = env.size(node.field.space)
    own = node.mask is None or bool(node.stages)
    first, comps = _layout(env, node.field, node.step, own)
    box = env.box(node.field) or (None, None)
    sides = tuple(None if b is None else tuple(b.shape) for b in box)
    held = node.mask is not None
    fn = setup.built(
        "retract",
        steps.retraction,
        node.field,
        "gen_retract",
        comps,
        0 if own else None,
        sides,
        held,
        True,
    )
    opt = setup.choices  # (its block decided at the admission, `Setup.check`)
    block = opt.launch.retract_block or 128
    norms = setup.scratch("norms", (n, 2), "retract", node.field)

    def run(bufs, env):
        x = bufs[node.values]
        mask = None if node.mask is None else bufs[node.mask]
        args = dict(X=x, D=bufs[node.step], Mask=mask, Lo=box[0], Hi=box[1])
        args |= dict(Out=bufs[node.out], Norm=norms, N=len(x), F=first, B=block)
        work.kernel(fn, ((len(x) + block - 1) // block,), **args)
        sums = norms.sum(0)
        sums = sums if bufs.device else sums.tolist()
        for b, v in zip(node.norms, sums, strict=True):
            bufs[b] += v

    return run


def sample(work, node):
    """A line search's trial point (`plan.torch.sample`'s): each moved field's trial
    rows by the retraction at the alpha in its buffer (`steps.retraction`), then a
    factor at a time the merit and its slope along the steps there (`K.observation`'s
    sample: a cost and a slope a lane, summed by torch as the torch Sample sums), the
    trial step's squared norm and the steps' largest magnitude. Each is a 0-d tensor
    of the device: nothing is read on the host, under either law."""
    setup, env, staged = work.setup, work.setup.env, {s.field for s in node.stages}
    opt = setup.choices  # (its block decided at the admission, `Setup.check`)
    block, B = opt.launch.retract_block or 128, opt.fold.block
    moves, layouts = [], {}
    alpha = setup.own("alpha", (), ("sample",), ("sample",))
    for j, f in enumerate(node.fields):
        vt, n = types.View(f.type), env.size(f.space)
        own = node.masks[j] is None or f in staged  # (its rows' own steps)
        first, comps = _layout(env, f, node.steps[j], own)
        box = env.box(f) or (None, None)
        sides = tuple(None if b is None else tuple(b.shape) for b in box)
        name = "gen_sample_retract"
        fn = setup.built(
            "retract", steps.retraction, f, name, comps, first, sides, False, True, True
        )
        trial = setup.own(
            f"trial{j}",
            (n, len(vt.storage)),
            ("sample",) + HOST,
            ("sample",),
            life=Lifetime.OUTER,
        )
        work.bound(node.trial[j], trial)
        norms = setup.scratch(f"norms{j}", (n, 2), "sample", f)
        moves.append((fn, n, box, trial, norms))
        layouts[node.trial[j]] = (j, None if own else (first, comps))
    kernels = []
    for k, f in enumerate(node.factors):
        n = env.size(f.space)
        fixed = node.fixed[k] and tuple(g.buffer.block[0] for g in node.fixed[k])
        moved = {
            i: layouts[g.buffer]
            for i, g in enumerate(node.gathers[k])
            if g.buffer in layouts
        }
        laid = {i: lay for i, (_, lay) in moved.items()}
        tables32 = setup.choices.fold.index32
        fn = setup.built(
            "sample",
            K.observation,
            f,
            (),
            None,
            True,
            fixed,
            sample=laid,
            tables32=tables32,
        )
        setup.narrow(_Gathers(node), k, (fn,))
        out = setup.own(f"sampled{k}", (2, n), ("sample",), ("sample",))
        kernels.append((fn, n, moved, out))

    def run(bufs, env):
        a = bufs[node.alpha]
        a = a if torch.is_tensor(a) else alpha.fill_(a)  # (the host law's number)
        step_sq, most = None, torch.zeros((), dtype=torch.float64, device=a.device)
        for j, (fn, n, box, trial, norms) in enumerate(moves):
            d = bufs[node.steps[j]]
            args = dict(X=bufs[node.values[j]], D=d, Mask=None, Lo=box[0], Hi=box[1])
            args |= dict(Out=trial, Norm=norms, N=n, B=block, Alpha=a)
            if n:
                work.kernel(fn, ((n + block - 1) // block,), **args)
            bufs[node.trial[j]] = trial
            share = norms[:, 1].sum()
            step_sq = share if step_sq is None else step_sq + share
            if d.numel():  # (Python's max: a NaN magnitude keeps the largest so far)
                v = d.abs().amax()
                most = torch.where(v > most, v, most)
        total = None
        for k, (fn, n, moved, out) in enumerate(kernels):
            if not n:
                continue
            args = work.inputs(node.gathers[k], node.fixed[k], bufs, env)
            args |= {f"D{i}": bufs[node.steps[j]] for i, (j, _) in moved.items()}
            args |= dict(N=n, B=B, Cost=out[0], Slope=out[1])
            work.kernel(fn, ((n + B - 1) // B,), **args)
            share = torch.stack((out[0].sum(), out[1].sum()))
            total = share if total is None else total + share
        if total is None:
            total = torch.zeros(2, dtype=torch.float64, device=a.device)
        merit, slope = (0.5 * total).unbind()
        for b, v in zip(node.sampled, (merit, slope, step_sq, most), strict=True):
            bufs[b] = v

    return run


class _Gathers:
    """A Sample's inputs as `Setup.narrow` reads a node's: no stored ones."""

    def __init__(self, node):
        self.gathers, self.fixed = node.gathers, node.fixed
        self.stored = ((),) * len(node.factors)


def declared(setup, nodes) -> frozenset:
    """The buffers the launch of `nodes` keeps apart (`Work.private`), from the shapes
    its stages bind, before anything is made."""
    env, kept, bound = setup.env, [], {}
    for node in nodes:
        if isinstance(node, N.Linearize) and node.eliminate is None:
            kept += [node.direct]
        elif isinstance(node, N.Linearize):
            n, d = env.size(node.eliminate.space), types.tangent(node.eliminate.type)
            kept += [node.rows, node.direct]
            bound[node.pivots] = (n, d, d + 2)
            bound |= {node.scale: (n, d)} if node.scale is not None else {}
        elif isinstance(node, N.Products):
            kept += [node.rows, node.pivots]
            if not isinstance(node.out[0].port, N.ReducedProduct):
                kept.append(node.out)
        elif isinstance(node, N.Assemble):
            R = env.spans(node.system.port)[None]
            others = setup.others(node)  # (the blocks other runs wrote are not kept)
            own = tuple(b for b in node.direct if b not in others)
            local = tuple(
                p for p in node.products if not isinstance(p[0].port, N.ReducedProduct)
            )
            kept += [local, own]
            bound |= {node.diagonal: (R,), node.raw: (R,), node.gradient: (R,)}
            pattern = setup.buffers.specs[node.system].pattern
            bound[node.system] = (R, R) if pattern is None else (pattern.nnz,)
        elif isinstance(node, N.Backsub) and not node.stages:  # (a stage's: ports)
            kept += [node.rows, node.pivots]
        elif isinstance(node, N.Evaluate) and node in setup.apart:
            kept += setup.apart[node]
        elif isinstance(node, N.Refresh):
            b = node.out.buffer
            bound[b] = (env.size(b.port.space), len(b.port.nodes))
        elif isinstance(node, N.Damp):
            R = env.spans(node.system.port)[None]
            bound |= {node.out[0]: (R, R), node.out[1]: (R,), node.scale: (R,)}
    same = {b for b, shape in bound.items() if setup.buffers.specs[b].shape == shape}
    return (frozenset(named(tuple(kept), [])) | set(bound)) - same


_STAGES = {
    N.Linearize: linearize,
    N.Products: contract,
    N.Assemble: assemble,
    N.Backsub: backsub,
    N.Evaluate: merit,
    N.Refresh: refresh,
    N.Damp: damp,
    N.Stop: stop,
    N.Retract: retract,
    N.Sample: sample,
}

__all__ = ["Work", "bits_max"]
