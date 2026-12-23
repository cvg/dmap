# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The generated kernels' builder and the fold: `Gen`, a kernel's IR built from a
factor's traced graph, and the observation fold with its normal products.

Observation kernels contract AD rows inline, or stage selected columns in private
fp64 scratch before contraction when splitting. Own/E have explicit atomic ownership.
Subsequent kernels factor each lane, solve its cross block, and reduce by set.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import reduce
from operator import add, mul

from dsolve import expr as ex
from dsolve.compiler.kernel import ir as K
from dsolve.compiler.kernel.build import KernelBuilder
from dsolve.compiler.plan.trace import FoldPair, traced
from dsolve.compiler.kernel.ir import InBind as Bind
from dsolve.factors import TrivialLoss
from dsolve.factors.loss import recorded
from dsolve.ir import TableSchema
from dsolve.ir.nodes import NATIVE_TYPES, native
from dsolve.ir.residual import jacobian

from . import local, regular
from .choices import STORED, OperationPrecision


def total(xs):
    return reduce(add, xs)


MEMBER = ("lane", "view")
WIDTH = {"f32": 32, "f64": 64}  # (a stored type's, `Gen.kept`)


def listed_lanes(kb, block: str, idx: str, cnt: str) -> tuple:
    """A program's lanes read from a lane list, `block` lanes a program: its entries
    at the pointer `idx`, their count at `cnt` -> (the prologue: p the program's
    positions, m p below the count, o the entry at p; the early return of a program
    past the count, `kb`'s). The one rule of a lane list's addressing: every kernel
    over a lane list takes its lanes here (`Gen.lanes`, the lane carrier's decision).
    """
    first = K.program_id(0) * K.sym(block)
    pro = [
        K.Def("p", first + K.arange(0, K.sym(block))),
        K.Def("m", K.sym("p") < K.load(K.sym(cnt))),
        K.Def("o", K.load(K.sym(idx) + K.sym("p"), K.sym("m"), 0)),
    ]
    return pro, kb.nest(K.If(first >= K.load(K.sym(cnt))), [kb.ret()])


def runtime_grid(field):
    schema = getattr(field, "schema", None)
    return (
        schema if isinstance(schema, TableSchema) and schema.runtime_extents else None
    )


def row_abi(params, inputs, offset=0):
    """Only dynamic grids take the row stride, H, W and plane stride as integers."""
    static = []
    for slot, x in enumerate(inputs, offset):
        if runtime_grid(x.at.field):
            params.update({f"{key}{slot}": "i32" for key in "SYXT"})
        else:
            static.append(f"S{slot}")
    return tuple(static)


def bind_grid(args, i, gather):
    grid = runtime_grid(getattr(gather.buffer.port, "field", None))
    if grid:
        args.update((f"{key}{i}", n) for key, n in zip("YXT", grid.extents))


def gathered(z, x, i, component, source, index, mask, arithmetic="f64"):
    if component and runtime_grid(x.at.field):
        arg = "YXT"[component - 1] + str(i)
        name = "grid_" + arg
        z.pre.append(K.Def(name, K.sym(arg).to("f64")))
        return Bind.var(name)
    if isinstance(getattr(x.at.field, "schema", None), TableSchema):
        index = index.to("i64")
    binding = Bind.load(K.sym(source) + index * K.sym(f"S{i}") + component, mask)
    return (
        replace(binding, load_dtype=arithmetic, native=True)
        if native(x.at.field)
        else binding
    )


class Gen:
    """A generated class declares its launch ABI at each builder call.

    `params` maps runtime arguments to IR types. Integer entries are unspecialized
    even when the printed parameter has no annotation. `constants` declares the
    static structure (including tile widths and component strides).
    """

    def __init__(
        self,
        name,
        params,
        constants=(),
        precision=OperationPrecision(),
        *,
        storage="f64",
        arithmetic=None,
        inputs=(),
    ):
        self.compose = None
        # (`bound_rows`: each hoisted trace node's buffer, slot, width and level)
        self.hoisted = {}
        storage = (
            storage
            if isinstance(storage, dict)
            else {p: storage for p in ("Own", "E", "Direct")}
        )
        precision = replace(
            precision,
            storage=tuple((storage | dict(precision.storage)).items()),
            arithmetic=arithmetic or precision.arithmetic,
        )
        self.precision = precision
        params = params | {p: "*" + t for p, t in precision.storage if p in params}
        # Physical inputs override storage policy. Only the selected scalar
        # is promoted to the operation's arithmetic.
        for i, x in enumerate(inputs):
            if native(x.at.field):
                params[f"V{i}"] = "*" + NATIVE_TYPES[x.at.field.schema.dtype]
        self.float_reads = {p for p, t in params.items() if t.startswith("*f")}
        self.g = ex.Graph()
        self.kb = KernelBuilder(
            name,
            [(p, None, None) for p in params]
            + [(p, "constexpr", None) for p in constants],
            types=params,
        )
        self.pre, self.loops, self.body, self.outputs, self.atomic = (
            [],
            [],
            [],
            set(),
            set(),
        )
        self.constants, self.finished = constants, False

    def read(
        self,
        name,
        ptr,
        offset,
        mask="m",
        other=0.0,
        level=("lane",),
        dtype=None,
        base=None,
    ):
        # (`base`: one address, the offsets constant)
        at = K.sym(ptr) + offset if base is None else (K.sym(ptr) + base) + offset
        self.kb.bind({name: Bind.load(at, mask, other)})
        value = self.g.input(name, level)
        return (
            ex.cast(value, dtype or self.precision.arithmetic)
            if ptr in self.float_reads
            else value
        )

    def loss(self, factor):
        """Bind the loss's phase-only expressions as device scalar arguments."""
        loss = recorded(TrivialLoss() if factor.loss is None else factor.loss)
        feed = {}
        for name, _ in loss.scalars:
            if name not in self.kb.param_types:
                self.kb.vocab.append((name, None, None))
                self.kb.param_types[name] = "*f64"
                self.float_reads.add(name)
            feed[name] = self.read(name + "_value", name, 0, mask=None, level=())
        return loss.bound(feed)

    def var(self, name, layout=None):
        self.kb.bind({name: Bind.var(layout or name)})
        return self.g.input(name, ("lane",))

    def acc(self, name, dtype="f64"):
        """A lane's accumulator over the walk of its members (the program's own)."""
        self.pre.append(self.kb.zeros(name, (K.sym("B"),), dtype))
        self.kb.bind({name: Bind.var(name, late=True)})
        return self.g.input(name, ("lane",))

    def put(self, ptr, offset, value, mask="m", atomic=False, into=None, base=None):
        self.outputs.add(ptr)
        if atomic:
            self.atomic.add(ptr)
        into = self.body if into is None else into
        at = K.sym(ptr) + offset if base is None else (K.sym(ptr) + base) + offset
        into.append(self.kb.store(at, value, mask, atomic))

    def kept(self, ptr, offset, value, stored):
        """`put` of a value this run takes for later runs, as they read it back: a
        taking run uses what it stores, the computation of a reading run. Rounded to
        `stored` where that is narrower than the arithmetic, else the value itself."""
        self.put(ptr, offset, value)
        if WIDTH[stored] >= WIDTH[self.precision.arithmetic]:
            return value
        return ex.cast(ex.cast(value, stored), self.precision.arithmetic)

    def program_sum(self, ptr, value):
        self.body += [
            self.kb.let("sum_" + ptr, ex.cast(value, self.precision.partial)),
            self.kb.block_sum(K.sym(ptr) + K.program_id(0), "sum_" + ptr, ordered=True),
        ]
        self.outputs.add(ptr)

    def lanes(self, listed=False, *, wide=False):
        """A program's B lanes, o, and their mask m. `listed`: the lanes of a lane
        list instead, its entries at `Idx` and their count at `Cnt` (the kernel's
        params): o the entry at the program's position p, m p below the count, and a
        program past the count returns at once."""
        if listed:
            pro, past = listed_lanes(self.kb, "B", "Idx", "Cnt")
            self.pre.extend((*pro, past))
            return
        pid = K.program_id(0)
        if wide:
            self.kb.param_types["N"] = "i64"
            pid = pid.to("i64")
        self.pre += [
            K.Def("o", pid * K.sym("B") + K.arange(0, K.sym("B"))),
            K.Def("m", K.sym("o") < K.sym("N")),
        ]

    def walk(self, pre, sums, bound="kmax", stores=()):
        """The loop over a lane's members, `bound` of them: `pre` its layout, `sums`
        {accumulator: term}, `stores` a member's own stores (`put(..., into=)`)."""
        body = [self.kb.accum(name, value) for name, value in sums.items()] + list(
            stores
        )
        self.loops.append(
            self.kb.loop("members", K.Loop("k", K.sym(bound)), body, pre=pre)
        )

    def position(self, row=None):
        """The layout of a walk over the positions k of a lane's cross row: its reduced
        column `col` and whether it has one (`mc`). `row`: the column table's row (the
        lane's, else its class's)."""
        row = K.sym("o") if row is None else row
        return [
            K.Def(
                "col",
                K.load(K.sym("Col") + row * K.sym("W") + K.sym("k"), K.sym("m"), -1),
            ),
            K.Def("mc", K.sym("m") & (K.sym("col") >= 0)),
        ]

    def tiles(self, pad, table, column_tile=None):
        """A program's lanes: one tile of at most B rows of ONE class (`Tile`: its
        class, its first position in `Rows`, the rows in class order, and its count),
        and the `pad`-wide tile's axes with the class's column of each (`table`)."""
        t, cls, g = K.sym("Tile") + K.program_id(0) * 3, K.sym("cls"), K.sym("gcol")
        lo, hi, size = column_tile or (0, 0, pad)
        # (no column tile: no offset in the text)
        shift = (lambda v, by: v + by) if column_tile else (lambda v, by: v)
        self.pre += [
            K.Def("cls", K.load(t)),
            K.Def("l", K.arange(0, K.sym("B"))),
            K.Def("m", K.sym("l") < K.load(t + 2)),
            K.Def(
                "o", K.load(K.sym("Rows") + K.load(t + 1) + K.sym("l"), K.sym("m"), 0)
            ),
            K.Def("gcol", K.cols(K.arange(0, size))),
            *([K.Def("gleft", g + lo), K.Def("gright", g + hi)] if column_tile else []),
            K.Def(
                "ca",
                self.index(
                    K.load(
                        shift(K.sym(table) + cls * pad + K.rows(K.arange(0, size)), lo)
                    ),
                    2,
                ),
            ),
            K.Def("cb", self.index(K.load(shift(K.sym(table) + cls * pad + g, hi)), 2)),
        ]

    # (an index table's entry in 32 bits when the bound sizes prove it: `index32` at
    # `level` or above)
    def index(self, value, level=1):
        return value.to("i32") if getattr(self, "index32", 0) >= level else value

    def scatter(self, tile, vector, column, excluded=()):
        """The ONE accumulation of a contracted tile: its square into the reduced
        system through the class's columns, its column `column` into `vector`."""
        ca, cb = K.sym("ca"), K.sym("cb")
        at = ca * K.sym("R") + cb
        mask = (ca >= 0) & (cb >= 0)
        for c in excluded:
            mask = (
                mask & K.ne(K.rows(K.arange(0, self.pad)), c) & K.ne(K.sym("gcol"), c)
            )
        self.body += [
            self.kb.tile_atomic("S", at, tile, mask),
            self.kb.tile_atomic(
                vector, ca + 0 * cb, tile, (ca >= 0) & K.eq(K.sym("gcol"), column)
            ),
        ]
        self.outputs |= {"S", vector}
        self.atomic |= {"S", vector}

    def finish(self):
        if self.finished:  # (its kernel shares the builder's lists: one a builder)
            raise ValueError(f"{self.kb.name}: a builder finishes one kernel")
        self.finished = True
        blocks = [
            self.kb.prologue(self.pre),
            *self.loops,
            self.kb.section("compute", self.body),
        ]
        return self.kb.kernel(
            blocks,
            contract=K.Contract(
                tuple(sorted(self.outputs)),
                self.constants,
                tuple((p, "rounds") for p in sorted(self.atomic)),
            ),
            params_from_reads=True,
        )


def _sampled(z, t, sample):
    """The tangent seeds of a line search's sample (`sample`: {input: None, its rows'
    own steps, or (first, components) of a reduced one}): each moved input's step
    symbols seeded by its step, every other one by zero, so the rows' derivative is
    taken on the trace as the Linearize's Jacobian is (a kink's operand included).
    -> (eps, seeds)."""
    eps = z.g.input("sample_eps", ("lane",))
    seeds = {s.id: z.g.const(0.0) for x in t.ins for s in x.step or ()}
    for i, layout in sample.items():
        steps, at = t.ins[i].step, K.sym(f"ix{i}")
        for c, s in enumerate(steps):
            if layout is None or c in layout[1]:
                lay = (0, range(len(steps))) if layout is None else layout
                where = lay[0] + at * len(lay[1]) + lay[1].index(c)
                seeds[s.id] = z.read(f"d{i}_{c}", f"D{i}", where)
    return eps, seeds


def guard_committed_cost(ir, port="Cost", flag="WRITE_COST"):
    """Specialize a factor fold's final cost write on its caller's demand: a body's
    Store or BlockSum into the selected cost port under its flag. Visit each block once.
    Refuse other writes or a write under a `pre` by name (`passes.effects` does
    not walk nests in the preamble)."""
    if port not in ir.contract.outputs:
        return ir
    ir.vocab.append((flag, "constexpr", True))
    ir.contract = replace(ir.contract, constexpr=(*ir.contract.constexpr, flag))
    blocks, seen = [(b, False) for b in ir.blocks], {id(b) for b in ir.blocks}
    for block, under in blocks:  # (it grows by each nested block)
        for first, body in ((True, block.pre), (False, block.body)):
            for i, e in enumerate(body):
                if isinstance(e, K.Block) and id(e) not in seen:
                    seen.add(id(e))
                    blocks.append((e, under or first))
                elif not _into_cost(e, ir.types, port):
                    continue
                elif under or first or not isinstance(e, (K.Store, K.BlockSum)):
                    at = f"{block.kind} {block.name!r}'s {('body', 'pre')[first]}"
                    why = "the guard nests a body's Store or BlockSum alone"
                    what = f"{ir.name}: {type(e).__name__} into {port} in {at}"
                    raise K.VerifyError(f"{what}: {why}")
                else:
                    if isinstance(e, K.BlockSum) and e.split_slot is not None:
                        e.split_guard = flag
                    guard = K.If(K.sym(flag))
                    body[i] = K.Block("nest", header=guard, body=[e], roots=e.vals())
    return ir


def _into_cost(e, types, port) -> bool:
    """Whether `e` writes into Cost (the verifier's writes, `passes.WRITES`, a Put)."""
    items = K._items(e.item) if isinstance(e, K.Layout) else (e,)
    at = [getattr(x, "addr", getattr(x, "ptr", None)) for x in items if type(x) in _PUT]
    at = [K.sym(a.name) if isinstance(a, K.Var) else a for a in at]
    return any(isinstance(a, K.Val) and K.pointer_base(a, types) == port for a in at)


_PUT = {K.Put, K.Store, K.TileStore, K.BlockSum, K.TileOrdered, K.TileAtomic}


def observation(
    f,
    cols,
    eliminated,
    evaluate=False,
    fixed_widths=None,
    output_rows=None,
    jacobian_columns=None,
    *,
    form=STORED,
    reduced=False,
    owned=(),
    pad=None,
    dot=("ieee", "f64"),
    gradient=False,
    part="all",
    name=None,
    lower_reads=None,
    arithmetic="f64",
    direct_layout="aos",
    stored=(),
    precision=OperationPrecision(),
    folded=(),
    storage="f64",
    precision_boundaries=None,
    destination="dense",
    class_tile=None,
    owner=None,
    identity_reads=False,
    back=False,
    cross_dtype=None,
    step32=False,
    index32=False,
    affine_places=False,
    inputs32=False,
    member_fp64=True,
    tables32=False,
    carry=(),
    kept=None,
    one_tile=False,
    residual_dot=False,
    cross_first=False,
    add_cross=(),
    live_tile=False,
    split_tile=False,
    stage=None,
    sample=None,
    widths=None,
    meets=(),
    statistics=None,
    compose=None,
):
    # (`sample`: {input: its step's layout} of the moved inputs, a line search's merit
    # and its slope along the steps a lane, `_sampled`)
    # (`statistics`: the landmark statistics of the rows this description linearizes,
    # `cols` none: a row's sums added at its eliminated row into Stat ((6, L) fp64,
    # `plan.torch.STATISTICS`' order, the terms `plan.torch.statistics` adds). True: the
    # factor observes the landmark; False: it is its own, the curvature alone)
    if evaluate and fixed_widths == ():
        params = dict(Cost="*f64", N="i32")
        params |= {} if sample is None else dict(Slope="*f64")
        z = Gen("gen_held_cost", params, ("B",), precision)
        z.lanes()
        if precision.partial == "f32":
            z.put("Cost", K.program_id(0), z.g.const(0.0), None)
        else:
            z.put("Cost", K.sym("o"), z.g.const(0.0))
        if sample is not None:
            z.put("Slope", K.sym("o"), z.g.const(0.0))
        return z.finish()
    eliminated = None if part == "direct" else eliminated
    t = traced(f)
    # (admitted: `Setup.structure` decides fold.inputs32 on each factor's arithmetic,
    # `Setup.arithmetic`, the one handed here)
    assert not inputs32 or (arithmetic == "f32" and precision_boundaries is None), (
        "fp32 input tables: every input is cast to fp32 at its read"
    )
    params = {f"V{i}": "*f32" if inputs32 else "*f64" for i in range(len(t.ins))}
    params |= {f"I{i}": "*i32" if tables32 else "*i64" for i in range(len(t.ins))}
    member_type = "*f64" if member_fp64 else "*f32"
    params |= {f"M{i}": member_type for i in range(len(t.ins))} | dict(OwnerRows="i32")
    params |= {f"F{i}": "*i1" for i in range(len(fixed_widths or ()))}
    params |= {f"FI{i}": "*i64" for i in range(len(fixed_widths or ()))}
    params |= {
        key: dtype
        for i in range(len(stored))
        for key, dtype in ((f"H{i}", "*f64"), (f"HI{i}", "*i64"))
    }
    params |= dict(
        Cost="*f64",
        Direct="*f64",
        Own="*f64",
        E="*f64",
        Basis="*f64",
        Lane=form.table,
        Place=form.table,
        Col=form.table,
        N="i32",
        L="i32",
        W="i32",
        S="*f64",
        G="*f64",
        R="i32",
        Raw="*f64",
        Diag="*f64",
        Tile="*i64",
        Rows="*i64",
        DCol="*i64",
        EAt="*i64",
        EN="*i64",
    )
    if destination == "block_csr":
        from .destination import PARAMS

        params |= PARAMS
    if sample is not None:
        params |= {f"D{i}": "*f64" for i in sample} | dict(Slope="*f64")
    if statistics is not None:
        params |= dict(Stat="*f64")
    if back:
        params |= dict(
            P="*f64",
            DX="*f32" if step32 else "*f64",
            DL="*f64",
            Model="*f64",
            Solved="*f64",
            BCol="*i64",
        )
    name = name or (
        ("gen_sample" if sample is not None else "gen_merit")
        if evaluate
        else "gen_owned_backsub"
        if back
        else "gen_statistics"
        if statistics is not None
        else "gen_observation"
    )
    if class_tile is not None:
        name += f"_ct_{class_tile[0]}_{class_tile[1]}"
    if output_rows is not None:
        name += f"_{output_rows[0]}_{output_rows[1]}"
    if jacobian_columns is not None:
        name += f"_jac_{jacobian_columns[0]}_{jacobian_columns[1]}"
    constants = ("B", *row_abi(params, t.ins))
    if compose:
        constants += tuple(compose.declare(params, len(t.ins)))
        precision = compose.storage(precision, len(t.ins))
    inputs = tuple(t.ins)
    if compose and compose.prior:
        inputs += tuple(traced(compose.prior[0][0]).ins)
    z = Gen(name, params, constants, precision, storage=storage, inputs=inputs)
    z.compose = compose
    if compose:
        z.prior_offset, z.cross_places = len(t.ins), []
        z.lower_reads, z.boundaries = lower_reads, precision_boundaries
    z.cross_rows = [] if back in ("jy", "jvp") else None
    z.g, z.index32, z.affine_places = t.valid.g, index32, affine_places
    z.tiles(pad, "DCol", class_tile) if pad else z.lanes()
    kinds = (owner.kinds or {}) if owner else {}
    z.owner_pre, z.owner_reads = [], set()
    for key in (k for k in kinds if k not in regular.ADDRESS):
        z.kb.vocab += [("C" + key, None, None), ("O" + key, None, None)]
        z.kb.param_types.update({"C" + key: "*i64", "O" + key: "*i64"})
    if owner is not None:
        from .owned import schedule

        schedule(
            z,
            pad,
            owner,
            evaluate=evaluate,
            back=back,
            cross_dtype=cross_dtype,
            carry=carry,
            one_tile=one_tile,
            add_cross=add_cross,
            live_tile=live_tile,
            split_tile=split_tile,
            meets=meets,
        )
    if (
        form.layout in ("classpos", "classrow")
        and eliminated is not None
        and not (evaluate or back or compose)
    ):
        # (unreachable: classpos and classrow need backsub.owner (A.class_major), which
        # needs fold.class_reads (NEEDS), and the eliminated input proves its owner kind
        # (`owned.reads`))
        assert kinds, "class-major cross rows: the owned fold with proved reads"
        z.owner_pre += [
            K.Def(
                name,
                z.index(K.load(K.sym(table) + K.sym("owner_row"), K.sym("owner_m"), 0)),
            )
            for name, table in (("e_at", "EAt"), ("e_n", "EN"))[
                : 2 if form.layout == "classpos" else 1
            ]
        ]
        if kinds.get("EAt") == regular.ADDRESS["EAt"]:  # (a class's base plus the row)
            z.kb.vocab += [("EBase", None, None), ("ENc", None, None)]
            z.kb.param_types.update(EBase="*i64", ENc="*i64")
            m, cls = K.sym("owner_m"), K.sym("owner_cls")
            at = K.load(K.sym("EBase") + cls) + K.sym("owner_row")
            z.owner_pre[-2:] = [
                K.Def("e_at", z.index(K.where(m, at, 0))),
                K.Def("e_n", z.index(K.where(m, K.load(K.sym("ENc") + cls), 0))),
            ]
    o = K.sym("o")
    owns_cost = (
        part != "own"
        and (output_rows is None or output_rows[0] == 0)
        and (jacobian_columns is None or jacobian_columns[0] == 0)
    )
    owns_cost &= class_tile is None or class_tile[:2] == (0, 0)
    owns_cost &= statistics is None
    rows = bound_rows(
        z,
        f,
        t,
        cols,
        eliminated,
        kinds=kinds,
        stored=stored,
        stage=stage,
        arithmetic=arithmetic,
        precision_boundaries=precision_boundaries,
        lower_reads=lower_reads,
        identity_reads=identity_reads,
        evaluate=evaluate,
        fixed_widths=fixed_widths if owns_cost else None,
        defer_bind=jacobian_columns is not None,
        sample=sample,
        back=back,
        folded=folded,
        ignored=owner.ignored if back == "jvp" else (),
        statistics=statistics,
    )
    if rows.slope is not None:
        z.put("Slope", o, rows.slope)
    if owns_cost:
        if precision.partial == "f32":
            z.program_sum("Cost", ex.where(z.var("cost_mask", "m"), rows.cost, 0.0))
        else:
            z.put("Cost", o, rows.cost)
    if evaluate:
        return z.finish()
    nc = sum(len(cs) for _, cs in cols)
    d = 0 if eliminated is None else len(t.ins[eliminated].step)
    if statistics is not None:
        from .owned import unread_binds_dropped

        z.pre.append(K.Def("lane", K.load(K.sym("Lane") + o, K.sym("m"), 0)))
        for k, v in enumerate(rows.statistics):
            z.put("Stat", K.sym("lane") + k * K.sym("L"), v, atomic=True)
        return unread_binds_dropped(z.finish())
    r, J, W = rows.residual, rows.jacobian, rows.weight
    if back == "jvp":
        z.tangent, J = [row[-1] for row in J], [row[:-1] for row in J]
    if jacobian_columns is not None:
        rows.stage(z, nc + d, jacobian_columns)
        return z.finish()
    if stage is not None:  # (the row-form stage: `local`)
        of = dict(owned=bool(kinds), folded=folded)
        r, J = local.reduce(z, r, J, W, cols, d, stage, reduced, pad, back, **of)
    return normal_products(
        z,
        r,
        J,
        W,
        nc,
        d,
        output_rows,
        form,
        reduced,
        owned,
        pad,
        dot,
        gradient,
        part,
        cols,
        rows.product_mask,
        direct_layout,
        folded,
        destination,
        class_tile,
        kept,
        residual_dot,
        cross_first,
        widths,
        meets,
    )


@dataclass
class BoundMerit:
    """Primary factor predicates and loss at the bound reads. `valid` includes
    the traced image test, `admitted` also requires positive weight. Invalid
    rows retain the loss's declared invalid cost. `rho` holds its value and
    first two derivatives before residual/Jacobian correction."""

    valid: ex.Expr
    admitted: ex.Expr
    rho: tuple
    cost: ex.Expr
    slope: ex.Expr | None


@dataclass
class BoundQuery(BoundMerit):
    """`BoundMerit` with what a row query reads (`bound_rows(query=True)`):
    `residual` the rows as evaluated (none masked), `weight` the base weight (its
    terms' product, not clamped)."""

    residual: list
    weight: ex.Expr


@dataclass
class BoundRows(BoundMerit):
    """Corrected rows of one member in retained, pivot, then local column order.
    The optional JVP is the last column. `weight` multiplies their normal
    products. A paired companion has its own weight folded into its rows and
    stays live on real lanes even when the primary is rejected (`product_mask`).
    """

    residual: list
    jacobian: list
    weight: ex.Expr
    product_mask: ex.Expr
    statistics: list | None
    bindings: dict

    def stage(self, z, width, jacobian_columns):
        """Write the selected Basis columns and bind only inputs of live effects."""
        r, J, W = self.residual, self.jacobian, self.weight
        nr, o = len(r), K.sym("o")
        stride = 1 + nr * (width + 1)
        if jacobian_columns[0] == 0:
            z.put("Basis", o * stride, W)
            for i in range(nr):
                z.put("Basis", o * stride + 1 + i, r[i])
        for c in range(*jacobian_columns):
            for i in range(nr):
                z.put("Basis", o * stride + 1 + nr + c * nr + i, J[i][c])
        # Bind after emitting effects: a derivative tile need not read every
        # primal input, and its dead gather indices disappear during lowering.
        live = z.kb.inputs_read()
        z.kb.bind(
            {name: binding for name, binding in self.bindings.items() if name in live}
        )


def bound_rows(
    z,
    f,
    t,
    cols,
    eliminated,
    *,
    kinds,
    stored=(),
    stage=None,
    arithmetic="f64",
    precision_boundaries=None,
    lower_reads=None,
    identity_reads=False,
    evaluate=False,
    fixed_widths=None,
    defer_bind=False,
    sample=None,
    back=False,
    folded=(),
    ignored=(),
    statistics=None,
    query=False,
    input_offset=0,
) -> BoundMerit | BoundRows:
    """Bind the traced factor and AD at the same reads, including a co-indexed FoldPair.

    Loads use the declared table types. Cast inputs to `arithmetic` at
    the read or at `precision_boundaries`' cuts. Paired residual values round
    from f64 to arithmetic after subtraction. AD, validity and admission use
    the bound expressions at their original cuts. Reuse those predicates.
    Scalar expressions admit FMA only under the kernel's resolved fp_fusion
    option. Basis stores the corrected operands in its declared type (default
    f64). Inline scalar products associate (W * left) * right. The packed
    dot casts each operand and sqrt(W) to the dot type before multiplying
    for a narrow tile. Cost uses the uncorrected squared norm. A program
    cost sum casts to precision.partial first. Final stores round to each
    destination's declared element type.
    """
    o = K.sym("o")

    def placed(key, general):
        """(index, level, mask) of a gathered input by its proved read kind
        (`owned.reads`): CLASS one scalar load per (program, member), OWNER one load per
        lane before the member loop (UNIFORM: the one row of a one-row field, the same
        way), MEMBER the member itself, else the general per-member index load."""
        if query:  # each supplied index addresses the bound table in semantic row order
            return general, ("lane",), "m"
        kind = kinds.get(key)
        if kind == "class":
            return (
                K.load(
                    K.sym("C" + key)
                    + K.sym("owner_cls") * K.sym("OwnerBound")
                    + K.sym("view")
                ),
                ("view",),
                None,
            )
        if kind == "uniform":
            return K.load(K.sym("C" + key)), ("lane",), None
        if kind == "owner":
            return K.sym("owner_row"), ("lane",), "owner_m"
        if kind == "membermajor":
            return K.sym("view") * K.sym("OwnerRows") + K.sym("owner_row"), MEMBER, "m"
        # (a ragged class's block)
        if kind == "membermajor2":
            return K.sym("owner_mstart") + K.sym("view") * K.sym("mstride"), MEMBER, "m"
        if kind == "ownermap":
            return (
                K.load(K.sym("O" + key) + K.sym("owner_row"), K.sym("owner_m"), 0),
                ("lane",),
                "owner_m",
            )
        return (
            (o if kind == "member" else general),
            (MEMBER if kinds else ("lane",)),
            "m",
        )

    at = [
        placed(
            f"I{i}",
            o
            if identity_reads and not x.at.path.maps
            else K.load(K.sym(f"I{i + input_offset}") + o, K.sym("m"), 0),
        )
        for i, x in enumerate(t.ins)
    ]
    # (the traced graph is shared: a level is part of an input's name)
    tag = {("lane",): "", ("view",): "_c", MEMBER: "_m"}
    named = lambda i, s: (
        ("prior_" if input_offset else "") + s.val.replace(".", "_") + tag[at[i][1]]
    )
    # Remove perturbation inputs only after automatic differentiation.
    replacements = {s.id: z.g.const(0.0) for x in t.ins for s in x.step or ()}
    replacements.update(
        {
            s.id: z.g.input(named(i, s), at[i][1])
            for i, x in enumerate(t.ins)
            for s in x.value
        }
    )
    if arithmetic != "f64" and precision_boundaries is None:
        replacements = {k: ex.cast(v, arithmetic) for k, v in replacements.items()}
    elif arithmetic == "f64":
        # (fp32 member copies read into fp64 arithmetic, an explicit record's: cast at
        # the read, as the declared parameter types ask)
        narrow = lambda i: z.kb.param_types.get(f"M{i}") == "*f32"
        member = {
            s.id
            for i, x in enumerate(t.ins)
            if at[i][1] == MEMBER and narrow(i)
            for s in x.value
        }
        replacements = {
            k: ex.cast(v, "f64") if k in member else v for k, v in replacements.items()
        }
    eps, seeds = (None, None) if sample is None else _sampled(z, t, sample)
    for i, read in enumerate(stored):
        nodes = read.buffer.port.nodes
        index, level, mask = placed(
            f"HI{i}", K.load(K.sym(f"HI{i}") + o, K.sym("m"), 0)
        )
        (z.owner_pre if kinds and level == ("lane",) else z.pre).append(
            K.Def(f"hi{i}", index)
        )
        for j, e in enumerate(nodes):
            z.hoisted[e.id] = (i, j, len(nodes), level)
            value = z.read(
                f"hoist{i}_{j}" + tag[level],
                f"H{i}",
                K.sym(f"hi{i}") * len(nodes) + j,
                mask,
                level=level,
            )
            if kinds and level == ("lane",):
                z.owner_reads.add(f"hoist{i}_{j}")
            replacements[e.id] = (
                ex.cast(value, arithmetic) if arithmetic != "f64" else value
            )
    roots = [*t.rows, t.valid, t.weight]
    wrt = list(cols) + (
        []
        if eliminated is None
        else [(eliminated, tuple(range(len(t.ins[eliminated].step))))]
    )
    wrt += list(stage.wrt if stage is not None else ())  # (its locals last)
    if not evaluate:
        roots += [row[c] for i, cs in wrt for row in jacobian(t, i) for c in cs]
    # (`backsub.tangent`: J dx a row, one forward sweep whose seeds are the steps of the
    # shared columns)
    if back == "jvp":
        into, skip, column = dict(folded), set(ignored), 0
        seeds = {s.id: t.valid.g.const(0.0) for x in t.ins for s in x.step or ()}
        for i, cs in cols:
            for c in cs:
                # (a column folded into another moves with that one's step)
                j = into[column] if column in into else column
                column += 1
                if j not in skip:
                    seeds[t.ins[i].step[c].id] = z.read(
                        f"dxv{j}", "DX", K.sym(f"bcol{j}"), f"bm{j}", level=("view",)
                    )
        # (every input is seeded: the named one is not read)
        roots += [ex.diff(row, t.ins[cols[0][0]].step[0], seeds) for row in t.rows]
    if sample is not None:  # (J d a row: the rows' derivative along the steps)
        roots += [ex.diff(row, eps, seeds) for row in t.rows]
    roots = ex.strip_implicit(
        ex.rebuild(roots, lambda n, _: replacements.get(n.id), z.g)
    )
    if lower_reads is not None:
        roots = lower_reads(z, roots, t)
    if arithmetic != "f64":
        inputs = [z.g.inputs[named(i, s)] for i, x in enumerate(t.ins) for s in x.value]
        casts = {x.id: ex.cast(x, arithmetic) for x in inputs}
        roots = (
            ex.replace(roots, casts)
            if precision_boundaries is None
            else precision_boundaries(roots, casts, t, f)
        )
    if isinstance(f, FoldPair):
        # Pixel residuals subtract nearby projections. Form their values in double
        # before the fp32 fold, leaving AD and the Gram in the operation's precision.
        point = {s.id: z.g.const(0.0) for x in t.ins for s in x.step or ()}
        point.update(
            {
                s.id: ex.cast(z.g.input(named(i, s), at[i][1]), "f64")
                for i, x in enumerate(t.ins)
                for s in x.value
            }
        )
        values = ex.strip_implicit(ex.replace(list(t.rows), point))
        roots[: len(values)] = [ex.cast(x, arithmetic) for x in values]
    bindings = {}
    live = {e.val for e in ex.toposort(roots) if e.op == "in"}
    live.update(named(i, t.ins[i].value[0]) for i, _, _ in t.terms)
    for i, x in enumerate(t.ins):
        index, level, mask = at[i]
        slot = i + input_offset
        (z.owner_pre if kinds and level == ("lane",) else z.pre).append(
            K.Def(f"ix{slot}", index)
        )
        for c, s in enumerate(x.value):
            name = named(i, s)
            if not stored or name in live:
                source = (
                    "M"
                    if kinds.get(f"I{i}") in ("membermajor", "membermajor2")
                    else "V"
                ) + str(slot)
                bindings[name] = gathered(
                    z, x, slot, c, source, K.sym(f"ix{slot}"), mask, arithmetic
                )
                if kinds and level == ("lane",) and bindings[name].kind == "load":
                    z.owner_reads.add(name)
    if not defer_bind:
        z.kb.bind(bindings)
    nr = len(t.rows)
    r, valid, weight = roots[:nr], roots[nr], ex.cast(roots[nr + 1], arithmetic)
    for i, coeff, power in t.terms:
        v = ex.cast(replacements[t.ins[i].value[0].id], arithmetic)
        p = (
            reduce(mul, [v] * abs(int(power)), z.g.const(1.0))
            if int(power) == power
            else ex.exp(abs(power) * ex.log(v))
        )
        weight = (
            weight
            * ex.cast(z.g.const(coeff), arithmetic)
            * (1.0 / p if power < 0 else p)
        )
    positive = ex.gt(weight, 0.0)
    active = ex.land(valid, positive)
    if sample is not None:  # (the rows moved by eps along J d, folded back at 0)
        r = [x + eps * dx for x, dx in zip(r, roots[nr + 2 :])]
    split = len(traced(f.first).rows) if isinstance(f, FoldPair) else nr
    raw, base = r, weight  # (`query`: no node made, a kernel's text as without it)
    extra = r[split:]
    r = [ex.where(active, x, 0.0) for x in r[:split]]
    weight = ex.maximum(weight, 0.0)
    loss = z.loss(f)
    rho = loss.evaluate(total(x * x for x in r), valid)
    cost = weight * ex.where(positive, rho[0], 0.0)
    if extra:
        extra_weight = ex.cast(z.g.const(traced(f.second).weight.val), arithmetic)
        cost = cost + extra_weight * total(x * x for x in extra)
    if fixed_widths is not None:
        held = z.g.const(True)
        for i, width in enumerate(fixed_widths):
            # (a class-read flag: through its class table)
            z.pre.append(
                K.Def(
                    f"fi{i}",
                    placed(f"FI{i}", K.load(K.sym(f"FI{i}") + o, K.sym("m"), 0))[0],
                )
            )
            for c in range(width):
                v = z.read(f"held{i}_{c}", f"F{i}", K.sym(f"fi{i}") * width + c)
                held = v if held is None else ex.land(held, v)
        cost = ex.where(held, 0.0, cost)
    slope = None
    if sample is not None:
        slope = ex.diff(cost, eps)
        values = ex.replace([cost, slope, *rho], {eps.id: z.g.const(0.0)})
        cost, slope = values[:2]
        rho = tuple(values[2:])
    if evaluate and query:
        return BoundQuery(valid, active, rho, cost, slope, raw, base)
    if evaluate:
        return BoundMerit(valid, active, rho, cost, slope)
    js, at = [], nr + 2
    for _, cs in wrt:
        js.append(
            [
                [
                    ex.where(active, roots[at + row * len(cs) + c], 0.0)
                    if row < split
                    else roots[at + row * len(cs) + c]
                    for c in range(len(cs))
                ]
                for row in range(nr)
            ]
        )
        at += nr * len(cs)
    J = [[v for j in js for v in j[row]] for row in range(nr)]
    # (J dx as one more column: the loss corrects it with the others)
    if back == "jvp":
        J = [
            row + [ex.where(active, roots[at + k], 0.0) if k < split else roots[at + k]]
            for k, row in enumerate(J)
        ]
    W = ex.where(active, weight * rho[1], 0.0)
    raw, irls = (r, J), W  # (no node made here: a fold's text is as without it)
    if loss.rule == "corrector" and loss.curved:
        r, corrected = loss.correct(r, J[:split], active, weight)
        J = corrected + J[split:]
        W = ex.where(active, 1.0, 0.0)
    sums = None
    if statistics is not None:  # (the pivot's block as the fold's Own sums it)
        sums = [total((W * row[-1]) * row[-1] for row in J[:split])]
        if statistics:
            jj = total(row[-1] * row[-1] for row in raw[1][:split])
            on = ex.where(active, weight, 0.0)
            sums += [on * jj, irls * total(x * x for x in raw[0]), irls, on]
            sums.append(ex.where(active, 1.0, 0.0))
        if extra:
            # The shared eliminated read has the same observation path in both blocks.
            jj = total((extra_weight * row[-1]) * row[-1] for row in J[split:])
            sums[0] += jj
            if statistics:
                rr = extra_weight * total(x * x for x in extra)
                sums[1:] = [
                    v + u
                    for v, u in zip(sums[1:], (jj, rr, extra_weight, extra_weight, 1.0))
                ]
    product_mask = active
    if extra:
        # Independent blocks share columns only after each block's own loss.
        scale = [ex.sqrt(W)] * split + [ex.sqrt(extra_weight)] * len(extra)
        r = [x * w for x, w in zip(r + extra, scale)]
        J = [[x * w for x in row] for row, w in zip(J, scale)]
        W, product_mask = z.g.const(1.0), z.var("inside", "m")
    return BoundRows(
        valid, active, rho, cost, slope, r, J, W, product_mask, sums, bindings
    )


def weighted_product(weight, left, right):
    """Match the weighted-left matrix product at the bound row precision."""
    return total((weight * x) * y for x, y in zip(left, right))


def recovered(z, folded=()):
    """The composed owner's `CongruenceRecover` (`schur.recover`, `plan.relation`): its
    coefficient over the cut's view-level hoisted reads, or none (a cut node not
    hoisted once per view, or a column of the relation `folded` with another's before
    the weight, keeps the ordinary direct Gram, every column formed). Its `name` and
    `src` are the caller's."""
    basis = z.compose and z.compose.recovery
    if not basis or not z.compose.placement or not z.compose.placement.slots:
        return None
    if {*basis.latent, *basis.sources} & {c for pair in folded for c in pair}:
        return None
    cert, inputs, at = basis.certificate, [], {}
    for m, n in enumerate(cert.cut):
        if n.id not in z.hoisted or z.hoisted[n.id][3] != ("view",):
            return None
        i, j, size, _ = z.hoisted[n.id]
        at[n.id] = K.sym(f"_rx{m}")
        inputs.append((f"_rx{m}", K.load(K.sym(f"H{i}") + K.sym(f"hi{i}") * size + j)))
    A = cert.coefficient(lambda n: at[n.id], K.const)
    return K.CongruenceRecover(
        None,
        None,
        basis.latent,
        basis.sources,
        tuple(tuple(A[k][c] for c in basis.columns) for k in basis.rows),
        tuple(inputs),
        cert.digest,
        tuple(cert.premise(lambda n: at[n.id])),
        z.compose.recover_tolerance,
        "RecoverRefused",
        z.compose.recover_guard,
        z.compose.recover_fp32,
    )


def cross_products(z, columns, weight, nc, point, recover):
    """A member's cross rows, before any views combine. Where the direct Gram uses
    the certified basis and the placed bucket chooses it, form E_source = A^T E_basis
    in the rows' precision. The same certificate binds A to the same hoisted cut;
    `recovered` has already checked every cut node is read once per view.
    """
    values = [weighted_product(weight, columns[nc + point], c) for c in columns[:nc]]
    if not recover or not z.compose.recover_cross:
        return values
    basis = z.compose.recovery

    def read(n):
        i, j, _, level = z.hoisted[n.id]
        return ex.cast(z.g.input(f"hoist{i}_{j}_c", level), z.precision.arithmetic)

    A = basis.certificate.coefficient(read, z.g.const)
    for latent, c in zip(basis.latent, basis.columns):
        values[latent] = sum(
            (
                values[s] * A[k][c]
                for s, k in zip(basis.sources, basis.rows)
                if (k, c) in basis.certificate.support
            ),
            z.g.const(0.0),
        )
    return values


def normal_products(
    z,
    r,
    J,
    W,
    nc,
    d,
    output_rows=None,
    form=STORED,
    reduced=False,
    owned=(),
    pad=None,
    dot=("ieee", "f64"),
    gradient=False,
    part="all",
    cols=(),
    active=None,
    direct_layout="aos",
    folded=(),
    destination="dense",
    class_tile=None,
    kept=None,
    residual_dot=False,
    cross_first=False,
    widths=None,
    meets=(),
):
    """One owner for the contraction, for inline AD and staged AD alike.
    `residual_dot` (`fold.residual_dot`): the residual's dot apart from the Gram's,
    over the same weighted fp32 columns. `cross_first` (`fold.cross_first`): the
    pivot and cross products scheduled before the Gram (they write other buffers).
    `widths` (`form.packed`): {input: its packed block's width}, the free columns of
    its field, of which the factor may write some (None: it writes them all)."""
    o = K.sym("o")

    def gram(a, b):
        return weighted_product(W, a, b)

    columns = list(zip(*J))
    for src, dst in folded:
        columns[dst] = [a + b for a, b in zip(columns[dst], columns[src])]
        columns[src] = [z.g.const(0.0) for _ in r]
    J = list(zip(*columns))
    gram_start = len(z.body)
    recover = None
    # The packed tile holds the kept columns followed by the residual.
    held = nc if kept is None else kept
    if not held:  # (a factor of the pivot alone: no product of retained columns)
        pass
    elif pad and dot[0] == "scalar":
        for i in range(held):
            a = K.load(K.sym("DCol") + K.sym("cls") * pad + i)
            for j in range(held + 1):
                v = ex.where(
                    z.var("sum_mask", "m"),
                    gram(columns[i], columns[j] if j < held else r),
                    0.0,
                )
                name = f"partial{i}_{j}"
                b = K.load(K.sym("DCol") + K.sym("cls") * pad + j)
                z.body += [
                    # Disjoint columns fold to literal zero, including the mask.
                    # The reduction still takes one value per lane.
                    z.kb.zeros(name, (K.sym("B"),), z.precision.arithmetic)
                    if v.op == "const" and v.val == 0
                    else z.kb.let(name, v),
                    z.kb.block_sum(
                        K.sym("Raw") + a
                        if j == held
                        else K.sym("S") + a * K.sym("R") + b,
                        name,
                    ),
                ]
                if i == j:
                    z.body.append(z.kb.block_sum(K.sym("Diag") + a, name))
                elif (min(i, j), max(i, j)) in meets and v.op != "const":
                    # (two columns of one place in some class: `owned.meets`)
                    on = K.where(K.eq(a, b), 1.0, 0.0).to("f64")
                    z.body += [
                        K.Layout(K.Def("d" + name, on)),
                        z.kb.block_sum(K.sym("Diag") + a, name, scale="d" + name),
                    ]
        z.outputs |= {"S", "Raw", "Diag"}
        z.atomic |= {"S", "Raw", "Diag"}
    elif pad:
        tile = [dict(enumerate([*row[:held], x])) for row, x in zip(J, r)]
        inside, scale = ex.land(active, z.var("inside", "m")), ex.sqrt(W)
        # (the weight inside the rounded row: a fp64 scale would widen the tile)
        if dot[1] != "f64":
            # (a constant weight is typed fp32: no mixed product)
            scale = ex.cast(scale, dot[1])
            tile = [
                {
                    c: ex.cast(x, dot[1]) * scale
                    for c, x in row.items()
                    if c < held or not gradient
                }
                for row in tile
            ]
            scale = z.g.const(1.0)
            # the gradient apart: fp64 sums of a program
            for c in range(held if gradient else 0):
                z.pre.append(z.kb.zeros(f"g{c}", (K.sym("B"),), "f64"))
                at = K.sym("Raw") + K.load(K.sym("DCol") + K.sym("cls") * pad + c)
                z.body += [
                    z.kb.accum(f"g{c}", ex.where(inside, gram(columns[c], r), 0.0)),
                    z.kb.block_sum(at, f"g{c}"),
                ]
        result, column = "G", held
        if residual_dot:
            # (the same rounded sqrt(W) J and sqrt(W) r as the joined Gram: only the
            # column layout changes)
            # (unreachable: a fold keeps fold.residual_dot where A.residual_dot and
            # A.residual_dot_width pass (`Setup.settle`: fp32 dots that are not scalar,
            # no gradient apart, no column tile))
            assert dot[1] == "f32" and not gradient and not class_tile
            left = [{c: x for c, x in row.items() if c < held} for row in tile]
            right = [{0: row[held]} for row in tile]
            z.body.append(
                z.kb.gram_split(
                    "G", left, right, scale, inside, pad, dot[0], ("aa", "ab")
                )
            )
            result = "G_aa"
        elif class_tile:
            lo, hi, size = class_tile
            left = [
                {c - lo: x for c, x in row.items() if lo <= c < lo + size}
                for row in tile
            ]
            right = [
                {c - hi: x for c, x in row.items() if hi <= c < hi + size}
                for row in tile
            ]
            split_gram = z.kb.gram_split(
                "G", left, right, scale, inside, size, dot[0], ("ab",)
            )
            split_gram.name = z.kb.var("G", "tile", K.Ty(dot[1]))
            z.body.append(split_gram)
            result, column = "G_ab", nc - hi
        else:
            if z.compose and z.compose.direct_columns is not None:
                tile = [
                    {c: x for c, x in row.items() if c in z.compose.direct_columns}
                    for row in tile
                ]
            recover = recovered(z, folded)
            if recover:
                tile = [
                    {c: x for c, x in row.items() if c not in recover.latent}
                    for row in tile
                ]
            gram_tile = z.kb.gram("G", tile, scale, inside, pad, *dot)
            gram_tile.symmetric_split = bool(
                z.compose and z.compose.placement and z.compose.placement.slots
            )
            z.body.append(gram_tile)
            if recover:
                recover.name = z.kb.var("Gr", "tile", K.Ty("f32"))
                recover.src = gram_tile.name
                z.body.append(recover)
                result = "Gr"
        if residual_dot:
            ca, cb = K.sym("ca"), K.sym("cb")
            z.body += [
                z.kb.tile_atomic(
                    "S", ca * K.sym("R") + cb, "G_aa", (ca >= 0) & (cb >= 0)
                ),
                z.kb.tile_atomic(
                    "Raw", ca + 0 * cb, "G_ab", (ca >= 0) & K.eq(K.sym("gcol"), 0)
                ),
            ]
            z.outputs |= {"S", "Raw"}
            z.atomic |= {"S", "Raw"}
        else:
            z.scatter(result, "Raw", column)
        ca, cb = K.sym("ca"), K.sym("cb")  # (a column read twice: every pair of it)
        z.body.append(
            z.kb.tile_atomic("Diag", ca + 0 * cb, result, (ca >= 0) & K.eq(ca, cb))
        )
        z.outputs.add("Diag")
        z.atomic.add("Diag")
    gram_end = len(z.body)
    if reduced:
        z.pre += [
            K.Def(f"c{i}", K.load(K.sym("Col") + o * nc + i, K.sym("m"), 0))
            for i in range(nc)
        ]
    for i in range(*(output_rows or (0, 0 if pad or part == "own" else nc))):
        for j in range(nc + 1):
            roles = [role for role, cs in cols for _ in cs]
            if reduced and form.lower and j < nc and roles[i] == roles[j] and i < j:
                # same input row: its ordered distinct components prove upper-only
                continue
            v = gram(columns[i], columns[j] if j < nc else r)
            if not reduced:
                offset = (
                    (i * (nc + 1) + j) * K.sym("N") + o
                    if direct_layout == "soa"
                    else o * nc * (nc + 1) + i * (nc + 1) + j
                )
                z.put("Direct", offset, v)
            elif j == nc:
                z.put("G", K.sym(f"c{i}"), v, atomic=True)
            else:
                ca, cb = K.sym(f"c{i}"), K.sym(f"c{j}")
                address = ca * K.sym("R") + cb
                if destination == "block_csr":
                    from .destination import address as sparse_address

                    address = sparse_address(o, i, j, ca, cb, nc, K.sym("m"))
                z.put(
                    "S",
                    address,
                    v,
                    K.sym("m") & (ca >= cb)
                    if form.lower or destination == "block_csr"
                    else "m",
                    atomic=True,
                )
    if (
        d
        and part != "direct"
        and (output_rows is None or output_rows[0] == 0)
        and (class_tile is None or class_tile[:2] == (0, 0))
    ):
        z.pre.append(K.Def("lane", K.load(K.sym("Lane") + o, K.sym("m"), 0)))
        # (a packed block's rows are its field's free columns apart, `widths` by
        # input: the columns a factor writes where it writes them all)
        if form.packed:
            wide = [widths[x] if widths else len(cs) for x, cs in cols for _ in cs]
        for i in range(d):
            for j in range(d + 1):
                z.put(
                    "Own",
                    K.sym("lane") * d * (d + 1) + i * (d + 1) + j,
                    gram(columns[nc + i], columns[nc + j] if j < d else r),
                    atomic=True,
                )
            cross = (
                cross_products(z, columns, W, nc, i, recover)
                if recover and z.compose.recover_cross
                else None
            )
            for j in range(nc):
                source = [x for x, cs in cols for _ in cs][j] if cols else None
                # (`affine_places`: a block's places are its first one's plus the
                # column, proved by the adapter: one load a block and member)
                aff = bool(getattr(z, "affine_places", False) and pad)
                j0 = [x for x, cs in cols for _ in cs].index(source) if aff else j
                if aff and j == j0:
                    z.pre.append(
                        K.Def(
                            f"place{j0}",
                            z.index(K.load(K.sym("Place") + K.sym("cls") * nc + j0)),
                        )
                    )
                pos = (
                    K.sym(f"place{j0}") + (j - j0)
                    if aff
                    else z.index(
                        K.load(
                            K.sym("Place") + (K.sym("cls") if pad else o) * nc + j,
                            None if pad else K.sym("m"),
                            None if pad else 0,
                        )
                    )
                )
                if getattr(z, "cross_rows", None) is not None:
                    # (an entry's factors, for `back` "jy")
                    z.cross_rows.append(([W * x for x in columns[nc + i]], columns[j]))
                if getattr(z, "compose", None):
                    z.cross_places.append(pos)
                z.put(
                    "E",
                    pos + i * wide[j]
                    if form.packed
                    else form.at(d, i, pos, K.sym("lane"), "L"),
                    cross[j]
                    if cross is not None
                    else gram(columns[nc + i], columns[j]),
                    atomic=source not in owned,
                )
    if cross_first:
        # (unreachable: fold.cross_first passes A.residual_dot (class rows, no gradient
        # apart, no column tile) and A.gram_tile (a dot that is not scalar) on its fold
        # (`Setup.settle`), whose tile is padded)
        assert pad and dot[0] != "scalar" and not (reduced or gradient)
        assert class_tile is None
        # (disjoint buffers: the scalar products read the AD columns before the Gram
        # needs their weighted tile)
        z.body[gram_start:] = z.body[gram_end:] + z.body[gram_start:gram_end]
    return z.finish()


def observation_products(nr, nc, d, storage="f64", arithmetic="f64"):
    z = Gen(
        "gen_observation_products",
        dict(
            Basis="*f64",
            Direct="*f64",
            Own="*f64",
            E="*f64",
            Lane="*i64",
            Place="*i64",
            N="i32",
            L="i32",
            W="i32",
        ),
        ("B",),
        storage=storage,
        arithmetic=arithmetic,
    )
    z.lanes()
    o, stride = K.sym("o"), 1 + nr * (nc + d + 1)
    W = z.read("weight", "Basis", o * stride)
    r = [z.read(f"r{i}", "Basis", o * stride + 1 + i) for i in range(nr)]
    J = [
        [
            z.read(f"j{i}_{c}", "Basis", o * stride + 1 + nr + c * nr + i)
            for c in range(nc + d)
        ]
        for i in range(nr)
    ]
    return normal_products(z, r, J, W, nc, d, output_rows=(0, 0))


def observation_direct(nr, nc, d, storage="f64", arithmetic="f64"):
    """One lane per normal-product entry, so Direct stores are contiguous."""
    z = Gen(
        "gen_observation_direct",
        dict(Basis="*f64", Direct="*f64", N="i32"),
        ("B",),
        storage=storage,
        arithmetic=arithmetic,
    )
    z.lanes()
    q, stride = K.sym("o"), 1 + nr * (nc + d + 1)
    base = (q // (nc * (nc + 1))) * stride
    a, b = (q // (nc + 1)) % nc, q % (nc + 1)
    weight = z.read("weight", "Basis", base)
    left = [z.read(f"a{i}", "Basis", base + 1 + nr + a * nr + i) for i in range(nr)]
    right = [
        z.read(f"b{i}", "Basis", base + K.where(K.eq(b, nc), 1, 1 + nr + b * nr) + i)
        for i in range(nr)
    ]
    z.put("Direct", q, total((weight * x) * y for x, y in zip(left, right)))
    return z.finish()
