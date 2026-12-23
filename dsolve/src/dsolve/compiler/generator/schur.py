# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The class products: the Schur complement of an eliminated class into the reduced
system and its walk over a class's rows.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from dsolve import expr as ex
from dsolve.compiler.kernel import ir as K
from dsolve.solver import lm

from .choices import OperationPrecision, refuse
from .elimination import own_rows, point_pivot
from . import destination, kernels
from .kernels import Gen, total, weighted_product

#: the composed products' record of the recovery's refusals (`schur.recover`), one
#: int32 a solve: bit 1 a view's basis Gram cancelled past `schur.recover_tolerance`,
#: bit 2 its relation's premise failed (`PlanStages.refusals` reads it)
RECOVER_REFUSED = "recover refused"
RECOVERY_REFUSALS = (
    (1, "a view's recovered diagonal cancelled past schur.recover_tolerance"),
    (2, "a view's relative rotation off O(3) past fp32 storage"),
)


def checked_live_rows(live, width, places, prior, direct, *, declared=False):
    """Check a class's extent hint against every writer and retained direct column.
    Explicit invalid hints are refused; an inference can keep the general form.
    PriorPlaces contains (local row, global column), not two row writers.
    """
    maximum = int(places.max())
    if prior is not None:
        maximum = max(maximum, int(prior[:, 0].max()))
    if type(live) is not int or not maximum < live <= width:
        if declared and live != 0:
            refuse(
                "schur.live_rows",
                live,
                f"writer extent: need {maximum} < live <= {width}",
            )
        return 0
    # Packed direct columns are a prefix; Place also retains the folded writers.
    columns = min(direct.shape[1], places.shape[1])
    mapped = direct[:, :columns] >= 0
    if (mapped & (places[:, :columns] < 0)).any():
        if declared:
            refuse("schur.live_rows", live, "retained direct column has no Place")
        return 0
    return live


def row_blocks(places, prior):
    """Conservative structural support: every pair of panels any writer can reach."""
    rows = set(int(p) // 8 for p in places.ravel() if p >= 0)
    if prior is not None:
        rows.update(int(p) // 8 for p in prior[:, 0] if p >= 0)
    return tuple((a, b) for b in sorted(rows) for a in sorted(rows) if a >= b)


def checked_row_support(hint, required, live, *, declared=False):
    """A mask may include extra blocks but must cover every possible writer pair."""
    panels_count = (live + 7) // 8
    valid = hint is None or (
        type(hint) is tuple
        and all(
            type(pair) is tuple
            and len(pair) == 2
            and all(type(i) is int for i in pair)
            and 0 <= pair[1] <= pair[0] < panels_count
            for pair in hint
        )
        and len(hint) == len(set(hint))
        and set(required) <= set(hint)
    )

    if not valid and declared:
        refuse(
            "schur.row_support",
            hint,
            "writer pairs need a unique lower mask within the live extent",
        )
    return valid


def sparse_row_support(required, live):
    """Propose a structural mask only when it excludes a live block.
    A complete mask can still be explicitly declared to request symmetric
    reorientation, but gives no structural sparsity to the ordinary plan.
    """
    panels_count = (live + 7) // 8
    return required if len(required) < panels_count * (panels_count + 1) // 2 else None


def column_tiled(column_tile, compact, vectors, pad) -> None:
    """A walk tiled by columns with scalar side sums (`compact`, `vectors`): not
    qualified, and tiles that do not cover the `pad`-wide row, raised before anything
    is made (`Setup.structure`)."""
    if column_tile and (compact or vectors):
        why = "column tiling with scalar side sums is not qualified"
        refuse("schur.column_tile", column_tile, why)
    if column_tile and pad % min(column_tile, pad):
        why = f"{column_tile}-wide column tiles do not cover the {pad}-wide padded row"
        refuse("schur.column_tile", column_tile, why)


def class_operands(width, pad, compact, column_tile, output_tile, walk, major):
    """(width, pad) of a `schur_class` call: the scene's class width and padded row,
    each None where the kernel reads none (`Setup.built`: the call's form is what the
    kernel reads). An output-tiled kernel reads no width, and its pad where its walk is
    not class-major. Otherwise a whole padded row is the launch's `TilePad` (no column
    tile), and the width is read where the columns are not compact."""
    if output_tile:
        return None, None if walk and major else pad
    return None if compact else width, pad if column_tile else None


@dataclass(frozen=True)
class PointOwner:
    """One CTA owns a complete tile of point rows and their square and vector.
    The normalized products consume rounded P. Only a later inverse reader
    requires Inv in memory. tile and triangular describe the stock output tiles.
    """

    solver: object
    landmark: bool
    form: object
    scale_type: str
    pivot_type: str
    store_inverse: bool
    tile: int
    triangular: bool
    lean: int = 0

    def pivot(self, z, row, own, *, damping_column=True, record_flags=True):
        settings = self.solver, self.landmark, self.form, False, False, self.scale_type
        return point_pivot(
            z,
            row,
            own,
            *settings,
            self.store_inverse,
            damping_column,
            record_flags=record_flags,
        )


def point_addresses(layout, vectors):
    """Check the vector-column loads at structural admission."""
    if vectors and layout != "class":
        refuse(
            "schur.point_products",
            True,
            "vector columns require padded class rows",
            "set form.layout to class or schur.vector_width to 0",
        )


def class_scale(hd, lean, arithmetic, pivot_type=None):
    """Scale for normalized scalar products from the rounded damped H.
    Both operands use inverse sqrt unless lean. Lean scales only the left by
    the reciprocal. The staged walk (lean=2) computes it in P's storage
    precision and rounds its PS buffer to fp32 before the Schur operation.
    """
    denom = hd + lm.SCALAR_REG
    if lean == 2:
        inv = 1.0 / denom if pivot_type == "f64" else ex.div_rn(1.0, denom)
        return ex.cast(ex.cast(inv, "f32"), arithmetic)
    return 1.0 / denom if lean else 1.0 / ex.sqrt(denom)


def scaled_operand(value, scale, arithmetic):
    """Round a Schur operand after its optional multiplication by the pivot scale."""
    return ex.cast(value if scale is None else value * scale, arithmetic)


def class_square(z, left, right, dot, name="X", transpose="a"):
    """Accumulate a signed product of bound tiles into this CTA's private acc.
    The caller rounds the operands to dot[1] and supplies the signed right tile.
    The dot's input precision sets its contraction, independently of scalar FMA.
    """
    return [
        z.kb.let(name, right),
        z.kb.dot_accum("acc", left, name, K.Literal(dot[0]), transpose),
    ]


def class_vector(z, left, gradient, term="rhs", result="v", axis=0):
    """The signed IEEE product of the same rounded left tile with the point
    gradient, summed over point lanes in operation arithmetic before publication."""
    return [z.kb.let(term, -left * gradient), z.kb.row_sum(result, term, axis=axis)]


@dataclass(frozen=True)
class ObservationProducts:
    """A point tile owns its member fold, optional one-row prior and pivot.
    Its cross columns are private strips. Only one strip-sized dot accumulator
    is live at a time, including for a wide class. Column addresses come from
    the bound observation places and SetClasses, independently of input roles.
    """

    point: PointOwner
    pad: int
    dot: tuple
    prior: tuple = ()
    vectors: tuple = ()
    placement: K.WarpRows | None = None
    direct_columns: tuple | None = None
    window_verdict: bool = False
    point_flags: bool = True
    split_costs: tuple = ()
    owner_per_split: bool = False
    vector_reassociate: bool = True
    prior_reassociate: bool = True
    cost_reassociate: bool = True
    live_rows: int = 0
    row_support: tuple | None = None
    prior_disjoint: bool = False
    row_banks: int = 1
    row_reuse_only: bool = False
    # (`plan.relation.DirectBasis`: the latent columns recovered at the range's end)
    recovery: object = None
    recover_tolerance: int = 4096  # (`schur.recover_tolerance`)
    recover_guard: bool = False  # (`schur.recover_guard`)
    recover_fp32: int = 0  # (`schur.recover_fp32`)
    recover_cross: bool = False  # (the placed bucket's `schur.recover_cross` choice)
    checked_rounding: bool = False

    @staticmethod
    def warp_rows(views, schur, keyed):
        """A placed bucket of `views` views at its record's warps and register cap
        (`schur.placed_warps`, `schur.placed_maxnreg`). `keyed`: a card row measured
        its view count (`cards.placed`): a TF32x3 dot over a power of two of view
        slots. Else the general placement that every other count shares."""
        warps, registers = schur.placed_warps, schur.placed_maxnreg
        if not keyed:
            return K.WarpRows(warps, registers, "B")
        slots = 1 << (views - 1).bit_length()
        return K.WarpRows(warps, registers, "B", "tf32x3", slots)

    @property
    def strip(self):
        if self.placement and self.placement.extent > 8 and self.pad % 64 == 0:
            return 64
        return min(32, self.pad)

    def tile_id(self):
        return K.sym("point_tile") if self.placement else K.program_id(0)

    @property
    def reductions(self):
        return (
            tuple(
                K.ReductionDestination(K.sym("owner_cls"), "point_tile", "f64", port)
                for port in ("S", "diag", "raw")
            )
            if self.prior
            else ()
        )

    def split_ranges(self, ir):
        # The parts of a source come from the launch grid (`setup.placed_split`),
        # so one compiled fold serves every split of every card and scene.
        part = K.program_id(1) * K.num_programs(0) + K.program_id(0)
        at = K.sym("Ranges") + part * 2
        first, stop = K.load(at), K.load(at + 1)
        loop = K.Loop("point_tile", stop, lo=first)
        last = K.If(K.eq(K.sym("point_tile") + 1, stop))
        # Only one product class occurs in a range. Its column maps and the
        # masks of both square scatters are invariant over all its point tiles.
        init, body = [], []
        if self.owner_per_split:
            # placed_ranges combines consecutive tiles of one source. Even the
            # final empty split may point one past the end of Tile.
            owner_addr = K.sym("Tile") + self.tile_id() * 3
            for e in ir.blocks[0].body:
                if (
                    isinstance(e, K.Layout)
                    and isinstance(e.item, K.Def)
                    and e.item.value is K.load(owner_addr)
                ):
                    init.append(
                        K.Layout(
                            K.Def(
                                "split_owner",
                                K.load(K.sym("Tile") + first * 3, first < stop, 0),
                            )
                        )
                    )
                    e.item = replace(e.item, value=K.sym("split_owner"))
                    break
        for e in K.walk(ir.blocks):
            if (
                isinstance(e, K.BlockSum)
                and K.pointer_base(e.ptr, ir.types) in self.split_costs
            ):
                if not e.ordered or e.scale is not None or e.dtype != "f64":
                    raise K.VerifyError(
                        "split cost requires an ordered FP64 tile publication"
                    )
                e.split_slot = K.sym("SplitBase") + part
                e.reassociate = self.cost_reassociate
        partial = None
        for effect in ir.blocks[-1].body:
            if not isinstance(effect, K.TileAtomic) or effect.ptr.name not in (
                "ProductS",
                "ProductV",
            ):
                partial = None
                body.append(effect)
                continue
            if partial is None:
                name = f"partial{len(init)}"
                partial = K.Var(name, "acc", K.Ty("f32"))
                shape = (self.strip,) * (2 if effect.ptr.name == "ProductS" else 1)
                init.append(K.Zeros(partial, shape, "f32"))
                body.append(K.TileAccum(partial, effect.src, None))
            body.append(
                K.Block("nest", header=last, body=[replace(effect, src=partial)])
            )
        ir.blocks[-1].body = body
        destination.carry_sums(ir, loop, init)
        ir.blocks = [
            K.Block("prologue", body=init),
            K.Block("nest", header=loop, body=ir.blocks, placement=self.placement),
        ]
        return ir

    def declare(self, params, inputs):
        constants = ["TAKE"]
        if self.placement:
            params["Ranges"] = "*i32"
        if self.split_costs:
            params["SplitBase"] = "i32"
        if self.window_verdict:
            params["WindowOK"] = "*i32"
        if self.recovery:  # (the guard's refusals: `RECOVER_REFUSED`)
            params["RecoverRefused"] = "*i32"
        p = self.point
        params.update(
            P="*" + p.pivot_type,
            Scale="*" + p.scale_type,
            OK="*f64",
            Mu="*f64",
            ProductS="*f32",
            ProductV="*f32",
            ProductCol="*i64",
        )
        if self.prior:
            prior, precision = self.prior
            params.update(
                PriorPlaces="*i64",
                PriorS="*f64",
                PriorRaw="*f64",
                PriorDiag="*f64",
                GlobalR="i32",
                PriorCost="*f64",
            )
            fields = kernels.traced(prior[0]).ins
            constants.extend(kernels.row_abi(params, fields, inputs))
            for i in range(len(fields)):
                slot = inputs + i
                params[f"V{slot}"] = "*" + precision.dtype(f"V{i}")
                params[f"I{slot}"] = params["I0"]
        return constants

    def storage(self, precision, inputs):
        "Drop unused linearize:0 V{k} entries and install the prior's shifted slots."
        kept = {
            p: t
            for p, t in precision.storage
            if not (p.startswith("V") and p[1:].isdigit() and int(p[1:]) >= inputs)
        }
        if self.prior:
            prior, prior_precision = self.prior
            for i in range(len(kernels.traced(prior[0]).ins)):
                kept[f"V{inputs + i}"] = prior_precision.dtype(f"V{i}")
        return replace(precision, storage=tuple(kept.items()))

    def start(self, z):
        if self.placement:
            z.pre.append(
                K.RowBuf(
                    "cross_rows",
                    self.pad,
                    36,
                    z.precision.dtype("E"),
                    invariant_writers=self.owner_per_split,
                    banks=self.row_banks,
                )
            )
            return
        for at in range(0, self.pad, self.strip):
            z.pre += [
                K.Def(f"local{at}", K.arange(0, self.strip) + at),
                z.kb.zeros(
                    f"cross_tile{at}", (K.sym("B"), self.strip), z.precision.dtype("E")
                ),
            ]

    def cross(self, z, name, pos, stable, unique=False):
        if self.placement:
            m = K.sym("owner_m" if stable else "m")
            return [
                K.RowAccum(
                    "cross_rows",
                    K.sym(name),
                    pos,
                    m,
                    z.precision.dtype("E"),
                    unique,
                    stable,
                )
            ]
        lane = K.rows(K.sym("owner_m" if stable else "m"))
        value = K.rows(K.sym(name).to(z.precision.dtype("E")))
        updates = []
        for at in range(0, self.pad, self.strip):
            mask = lane & K.eq(K.cols(K.sym(f"local{at}")), pos)
            effect = z.kb.tile_accum(f"cross_tile{at}", value, mask)
            if unique and self.placement and self.placement.slots:
                effect.column = K.ColumnRoute(
                    name, pos, at, self.strip, z.precision.dtype("E")
                )
            updates.append(effect)
        return updates

    def prior_rows(self, z, own):
        prior, p = self.prior
        f, cols, mine = prior
        # The proof binds exactly one prior observation at this point index.
        # Its gather slots follow the observation slots in the same kernel ABI.
        pre, z.pre = z.pre, []
        rows = kernels.bound_rows(
            z,
            f,
            kernels.traced(f),
            cols,
            mine,
            kinds={},
            arithmetic=p.expression or p.arithmetic,
            lower_reads=z.lower_reads,
            precision_boundaries=z.boundaries,
            input_offset=z.prior_offset,
            identity_reads=True,
        )
        z.body.extend(K.Layout(e) for e in z.pre)
        z.pre = pre
        retained, pivot = zip(*rows.jacobian, strict=True)
        r, w = rows.residual, rows.weight

        def gram(x, y):
            return weighted_product(w, x, y)

        mask = z.var("point_live", "owner_m")
        for j, right in enumerate((pivot, r)):
            own[j] += ex.cast(gram(pivot, right), self.point.scale_type)
        places = K.sym("PriorPlaces") + K.sym("owner_cls") * 2
        pos, col = K.load(places), K.load(places + 1)
        z.body += [
            z.kb.let("prior_cross", gram(pivot, retained)),
            *self.cross(z, "prior_cross", pos, True, unique=self.prior_disjoint),
            z.kb.let("prior_h", ex.where(mask, gram(retained, retained), 0.0)),
            z.kb.let("prior_g", ex.where(mask, gram(retained, r), 0.0)),
        ]
        sums = [
            z.kb.block_sum(K.sym("PriorS") + col * K.sym("GlobalR") + col, "prior_h"),
            z.kb.block_sum(K.sym("PriorDiag") + col, "prior_h"),
            z.kb.block_sum(K.sym("PriorRaw") + col, "prior_g"),
        ]
        for effect, declared in zip(sums, self.reductions, strict=True):
            effect.destination = declared
            effect.reassociate = self.prior_reassociate
        z.body.append(K.Block("nest", header=K.If(col >= 0), body=sums))
        z.body += [
            z.kb.let("prior_cost", ex.where(mask, ex.cast(rows.cost, p.partial), 0.0)),
            z.kb.block_sum(
                K.sym("PriorCost") + self.tile_id(), "prior_cost", ordered=True
            ),
        ]
        z.outputs.update(("PriorRaw", "PriorS", "PriorDiag", "PriorCost"))
        z.atomic.update(("PriorRaw", "PriorS", "PriorDiag"))

    def square_modes(self, i, j, valid):
        """Vector-column entries use IEEE products, other entries the declared dot."""
        if self.dot[0] == "ieee":
            return [(self.dot, valid)]
        vector = None
        for start, axis in ((i, K.rows), (j, K.cols)):
            lane = axis(K.sym(f"local{start}"))
            for c in self.vectors:
                if start <= c < start + self.strip:
                    mask = K.eq(lane, c)
                    vector = mask if vector is None else vector | mask
        if vector is None:
            return [(self.dot, valid)]
        return [
            (self.dot, valid & K.eq(vector, 0)),
            (("ieee", self.dot[1]), valid & vector),
        ]

    def products(self, z, names):
        p = self.point
        row = K.sym("owner_row")
        z.body.append(K.Layout(K.Def("o", row)))
        first = set(z.kb.binds)
        own = [ex.cast(z.var(n), p.scale_type) for n in names]
        if self.prior:
            self.prior_rows(z, own)
        z.put("Own", row * 2, own[0])
        h = p.pivot(z, row, [own], damping_column=False, record_flags=self.point_flags)
        if self.window_verdict:
            z.body.append(K.WindowAll("WindowOK", z.kb.val(h.ok), K.sym("m")))
            z.outputs.add("WindowOK")
        hd, q = [ex.cast(v, p.pivot_type) for v in h.rows[0][:2]]
        if self.placement:
            cls = K.load(K.sym("Source") + K.sym("cls"))
            ps = class_scale(hd, p.lean, z.precision.arithmetic, p.pivot_type)
            pq = scaled_operand(
                q, None if p.lean else z.var("class_scale", "point_scale"), p.pivot_type
            )
            z.body += [
                z.kb.let("point_scale", ps),
                z.kb.let("point_q", pq),
                K.RowProducts(
                    "cross_rows",
                    K.sym("point_scale"),
                    K.sym("point_q"),
                    cls * K.sym("W"),
                    K.sym("W"),
                    self.pad,
                    36,
                    p.pivot_type,
                    self.dot[0],
                    tuple(self.vectors),
                    p.triangular,
                    p.lean,
                    reassociate=self.vector_reassociate,
                    live_rows=self.live_rows,
                    row_support=self.row_support,
                    banks=self.row_banks,
                    row_reuse_only=self.row_reuse_only,
                    skip_zero_tiles=(
                        0 < self.placement.extent <= self.placement.warps and not p.lean
                    ),
                ),
            ]
            z.outputs.update(("ProductS", "ProductV"))
            z.atomic.update(("ProductS", "ProductV"))
            for n in z.kb.binds.keys() - first:
                z.kb.binds[n] = replace(z.kb.binds[n], late=True)
            return
        for name, value in (
            ("scale", class_scale(hd, p.lean, z.precision.arithmetic, p.pivot_type)),
            ("gradient", q),
        ):
            z.body += [
                z.kb.let("point_" + name, value),
                K.Layout(K.Def(name + "_tile", K.rows(K.sym("point_" + name)))),
            ]
        scale = z.var("class_scale", "scale_tile")
        q = scaled_operand(
            z.var("class_q", "gradient_tile"), None if p.lean else scale, p.pivot_type
        )
        cls = K.load(K.sym("Source") + K.sym("cls"))
        base = cls * K.sym("W")
        strips = range(0, self.pad, self.strip)
        for i in strips:
            col = K.load(K.sym("ProductCol") + base + K.sym(f"local{i}"))
            z.body.append(K.Layout(K.Def(f"dest{i}", col)))
            left = scaled_operand(z.var(f"cross_tile{i}"), scale, p.pivot_type)
            z.body += [
                z.kb.let(f"left{i}", left),
                *class_vector(z, left, q, f"rhs{i}", f"v{i}"),
                z.kb.tile_atomic("ProductV", base + col, f"v{i}", col >= 0),
            ]
        for i in strips:
            for j in strips:
                if p.triangular and i > j:
                    continue
                ca, cb = K.rows(K.sym(f"dest{i}")), K.cols(K.sym(f"dest{j}"))
                right = z.var(f"cross_tile{j}" if p.lean else f"left{j}")
                for dot, valid in self.square_modes(i, j, (ca >= 0) & (cb >= 0)):
                    z.body += [
                        z.kb.zeros("acc", (self.strip, self.strip), dot[1]),
                        *class_square(z, f"left{i}", -right, dot, f"x{i}_{j}"),
                    ]
                    parts = [(ca, cb, valid)]
                    if p.triangular:
                        # Each skipped reverse strip needs its own transposed scatter.
                        tile = min(p.tile, self.strip)
                        a = K.rows(K.sym(f"local{i}")) // tile
                        b = K.cols(K.sym(f"local{j}")) // tile
                        parts = [(ca, cb, valid & (a <= b)), (cb, ca, valid & (a < b))]
                    for a, b, live in parts:
                        z.body.append(
                            z.kb.tile_atomic(
                                "ProductS",
                                (base + a) * K.sym("W") + b,
                                "acc",
                                live,
                            )
                        )
        z.outputs.update(("ProductS", "ProductV"))
        z.atomic.update(("ProductS", "ProductV"))
        for n in z.kb.binds.keys() - first:
            z.kb.binds[n] = replace(z.kb.binds[n], late=True)


def schur_class(
    d,
    width,
    pad,
    dot=("ieee", "f64"),
    precision=OperationPrecision(),
    compact=False,
    vectors=(),
    normalize=False,
    upstream=False,
    output_tile=0,
    walk=False,
    major=False,
    outer=False,
    lean=False,
    vmask=False,
    once=False,
    live=False,
    ix32=False,
    *,
    storage="f64",
    column_tile=0,
    rows=None,
    point=None,
):
    """One program per tile of at most B eliminated rows of ONE class of block sets
    (the rows that share their retained blocks): acc = -E^T (inv E) over the tile in
    the dot unit, column `width` of a row the pivot's gradient, then ONE atomic
    scatter of the square and of the vector through the class's columns. `dot`: the
    dot unit's input precision and its operands' type (the rows stay fp64 in memory).
    `rows`: the walk's read kinds, of its rows ("Rows": "identity", the declared rows'
    positions) and its tiles' cross bases ("EAt": "base"), no table (`regular`)."""
    if point:
        point_addresses(point.form.layout, vectors)
    if output_tile:
        # (unreachable: `Setup.walk_tiles` sets an output tile under these alone)
        assert d == 1 and normalize and not vectors and not upstream
        return (
            schur_walk(
                pad,
                output_tile,
                precision,
                major,
                outer,
                lean,
                vmask,
                once,
                live,
                ix32,
                rows,
            )
            if walk
            else schur_tiles(pad, output_tile, precision)
        )
    full_tile = not column_tile
    z = Gen(
        "gen_point_products" if point else "gen_class_schur",
        dict(
            E="*f64",
            Inv="*f64",
            P="*f64",
            Rows="*i64",
            Tile="*i64",
            Col="*i64",
            S="*f64",
            V="*f64",
            N="i32",
            R="i32",
        )
        | (
            dict(
                Own="*f64",
                Scale="*f64",
                OK="*f64",
                Mu="*f64",
                EAt="*i64",
                ECount="*i64",
                W="i32",
            )
            if point
            else {}
        ),
        (("B", "TilePad") if full_tile else ("B",)) + (("TAKE",) if point else ()),
        precision,
        storage=storage,
    )
    column_tiled(column_tile, compact or normalize, vectors, pad)
    if full_tile:
        pad = K.sym("TilePad")
    tile = min(column_tile, pad) if column_tile else pad
    lo, hi = (
        (
            K.program_id(1) // (pad // tile) * tile,
            K.program_id(1) % (pad // tile) * tile,
        )
        if column_tile
        else (0, 0)
    )
    z.tiles(pad, "Col", (lo, hi, tile) if column_tile else None)
    z.pad = pad
    if normalize or vectors:
        # (unreachable: `Setup.specialize` decides schur.normalize and
        # schur.vector_width on A.scalar_pivot, and vector positions need the latter)
        assert d == 1, "scalar normalized Schur rule requires pivot width one"
    row = K.rows(K.sym("o"))
    z.pre += [
        K.Def("rm", K.rows(K.sym("m"))),
        K.Def("tm", K.sym("rm") & (K.sym("gcol") >= 0)),
        z.kb.zeros("acc", (tile, tile), dot[1]),
    ]
    if point:
        o = K.sym("o")
        h = own_rows(z, o, d)
        bound = point.pivot(z, o, h)
        # P is a storage boundary even when no load separates the operations.
        for j, name in enumerate(("hd", "qnorm")):
            value = ex.cast(bound.rows[0][j], point.pivot_type)
            z.body += [
                z.kb.let(name + "_lane", value),
                K.Layout(K.Def(name + "_tile", K.rows(K.sym(name + "_lane")))),
            ]
        if point.form.layout == "classpos":
            base = K.load(K.sym("EAt") + K.program_id(0)).to("i64") * 4
            z.pre += [
                K.Def("e_at", K.rows(base + K.sym("l"))),
                K.Def("e_n", K.load(K.sym("ECount") + K.sym("cls")).to("i64") * 4),
            ]
        if point.form.layout == "classrow":
            base = K.load(K.sym("EAt") + o, K.sym("m"), 0).to("i64")
            z.pre.append(K.Def("e_at", K.rows(base)))

    def address(i, c):
        if point and point.form.layout != "class":
            return K.sym("E") + point.form.at(d, i, c, row)
        return K.sym("E") + (row * d + i) * pad + c

    for i in range(d):
        z.body.append(
            z.kb.load_tile(
                f"E{i}",
                address(i, K.sym("gright" if column_tile else "gcol")),
                K.sym("rm") & (K.sym("cb") >= 0)
                if point and point.form.layout != "class"
                else "tm",
            )
        )
        if column_tile:
            z.body.append(
                z.kb.load_tile(
                    f"A{i}", K.sym("E") + (row * d + i) * pad + K.sym("gleft"), "tm"
                )
            )
    e = [ex.cast(z.var(f"e{i}", f"E{i}"), precision.arithmetic) for i in range(d)]
    lean = point.lean if point else 0
    isq = None
    if normalize:
        hd = z.var("hd", "hd_tile") if point else z.read("hd", "P", row * 3, "rm")
        if point and lean != 2:
            hd = ex.cast(hd, precision.arithmetic)
        isq = class_scale(
            hd, lean, precision.arithmetic, point.pivot_type if point else None
        )
    for i in range(d):
        x = total(
            z.read(f"inv{i}_{j}", "Inv", (i * d + j) * K.sym("N") + row, "rm") * e[j]
            for j in range(d)
        )
        if normalize:
            if not upstream:
                unscaled = e[i]
                e[i] = scaled_operand(e[i], isq, precision.arithmetic)
            x = unscaled if lean else e[i]
        left = f"A{i}" if column_tile else f"E{i}"
        if point or dot[1] != "f64" or precision.dtype("E") != "f64":
            left, x = f"A{i}", ex.cast(x, dot[1])
            z.body.append(
                z.kb.let(
                    left, ex.cast(z.var(f"a{i}", left) if column_tile else e[i], dot[1])
                )
            )
        z.body += class_square(z, left, -x, dot, f"X{i}")
        if compact:
            q = total(
                z.read(f"vq{j}", "P", row * d * (d + 2) + j * (d + 2) + d, "rm")
                * z.read(f"vi{i}_{j}", "Inv", (i * d + j) * K.sym("N") + row, "rm")
                for j in range(d)
            )
            if normalize:
                q = (
                    ex.cast(z.var("qnorm", "qnorm_tile"), precision.arithmetic)
                    if point
                    else z.read("qnorm", "P", row * 3 + 1, "rm")
                )
                q = scaled_operand(q, None if lean else isq, precision.arithmetic)
            z.body += class_vector(z, e[i], q, f"vq{i}_tile", f"vsum{i}") + [
                z.kb.tile_atomic(
                    "V",
                    K.load(K.sym("Col") + K.sym("cls") * pad + K.arange(0, pad)),
                    f"vsum{i}",
                    K.load(K.sym("Col") + K.sym("cls") * pad + K.arange(0, pad)) >= 0,
                ),
            ]
            z.outputs.add("V")
            z.atomic.add("V")
    local = K.arange(0, pad)
    cols = K.load(K.sym("Col") + K.sym("cls") * pad + local)
    for c in vectors:
        v = z.read(f"vector{c}", "E", row * pad + c, "rm")
        v = ex.cast(v * isq, precision.arithmetic) if normalize and not upstream else v
        z.body += [
            z.kb.let(f"vector{c}_tile", -e[0] * v),
            z.kb.row_sum(f"vector{c}_sum", f"vector{c}_tile", axis=0),
        ]
        dest = K.load(K.sym("Col") + K.sym("cls") * pad + c)
        mask = cols >= 0
        z.body.append(
            z.kb.tile_atomic("S", cols * K.sym("R") + dest, f"vector{c}_sum", mask)
        )
        for j in vectors:
            mask = mask & K.ne(local, j)
        z.body.append(
            z.kb.tile_atomic("S", dest * K.sym("R") + cols, f"vector{c}_sum", mask)
        )
    if point and point.triangular:
        ca, cb = K.sym("ca"), K.sym("cb")
        r, c = K.rows(local) // point.tile, K.cols(local) // point.tile
        real = (ca >= 0) & (cb >= 0)
        for at, mask in ((ca * K.sym("R") + cb, r <= c), (cb * K.sym("R") + ca, r < c)):
            z.body.append(z.kb.tile_atomic("S", at, "acc", real & mask))
        z.outputs.add("S")
        z.atomic.add("S")
    else:
        z.scatter(
            "acc",
            "V",
            -1 if compact else width - hi if column_tile else width,
            vectors,
        )
    return z.finish()


def schur_tiles(pad, T, p):
    z = Gen(
        "gen_class_schur_tiles",
        dict(
            E="*f32",
            P="*f32",
            Rows="*i64",
            Tile="*i64",
            Col="*i64",
            S="*f32",
            V="*f32",
            R="i32",
        ),
        ("B",),
        p,
    )
    t = K.sym("Tile") + K.program_id(0) * 3
    a = K.arange(0, T) + K.program_id(1) * T
    b = K.arange(0, T) + K.program_id(2) * T
    z.pre += [
        K.Def("cls", K.load(t)),
        K.Def("l", K.arange(0, K.sym("B"))),
        K.Def("m", K.sym("l") < K.load(t + 2)),
        K.Def("o", K.load(K.sym("Rows") + K.load(t + 1) + K.sym("l"), K.sym("m"), 0)),
        K.Def("rm", K.rows(K.sym("m"))),
        K.Def("ca", K.load(K.sym("Col") + K.sym("cls") * pad + a)),
        K.Def("cb", K.load(K.sym("Col") + K.sym("cls") * pad + b)),
        K.Def("ma", K.sym("rm") & (K.cols(K.sym("ca")) >= 0)),
        K.Def("mb", K.sym("rm") & (K.cols(K.sym("cb")) >= 0)),
        z.kb.zeros("acc", (T, T), p.dot[1]),
    ]
    row = K.rows(K.sym("o"))
    scale = class_scale(z.read("h", "P", row * 3, "rm"), 0, p.arithmetic)
    left = scaled_operand(
        z.read("a", "E", row * pad + K.cols(a), "ma"), scale, p.arithmetic
    )
    right = scaled_operand(
        z.read("b", "E", row * pad + K.cols(b), "mb"), scale, p.arithmetic
    )
    z.body += [
        z.kb.let("A", left),
        *class_square(z, "A", -right, p.dot),
        z.kb.tile_atomic(
            "S",
            K.rows(K.sym("ca")) * K.sym("R") + K.cols(K.sym("cb")),
            "acc",
            (K.rows(K.sym("ca")) >= 0) & (K.cols(K.sym("cb")) >= 0),
        ),
    ]
    q = scaled_operand(z.read("q", "P", row * 3 + 1, "rm"), scale, p.arithmetic)
    z.body += [
        *class_vector(z, left, q),
        z.kb.tile_atomic(
            "V", K.sym("ca"), "v", (K.sym("ca") >= 0) & K.eq(K.program_id(2), 0)
        ),
    ]
    z.outputs.update(("S", "V"))
    z.atomic.update(("S", "V"))
    return z.finish()


def schur_walk(
    pad,
    T,
    p,
    major=False,
    outer=False,
    lean=False,
    vmask=False,
    once=False,
    live=False,
    ix32=False,
    rows=None,
):
    """`schur_tiles` with the OUTPUT owned: a program is (a class's row range, a column
    tile pair). It walks its B-row steps into ONE dot accumulator and one gradient fold,
    then scatters once. Only the upper tile pairs walk: a pair above the diagonal
    scatters its mirror too."""
    from dataclasses import replace

    # (`outer`: the row range is the slowest axis)
    rid, pa, pb = (K.program_id(i) for i in ((2, 0, 1) if outer else (0, 1, 2)))
    # (`live`: a 1-D grid over the listed (row range, tile pair) programs that have a
    # step)
    if live:
        rid, pa, pb = (
            K.load(K.sym("Live") + K.program_id(0) * 3 + i) for i in range(3)
        )
    upper, above = pa <= pb, pa < pb
    # (`ix32`: the walk's table entries and addresses in 32 bits, sign-extended once at
    # the pointer: the adapter's bound check proves them)
    ix = (lambda v: v.to("i32")) if ix32 else (lambda v: v)
    z = Gen(
        "gen_class_schur_walk",
        dict(
            **({"PS": "*f32"} if lean == 2 else {}),
            E="*f32",
            P="*f32",
            Rows="*i64",
            Tile="*i64",
            Col="*i64",
            ClassPad="i32",
            S="*f32",
            V="*f32",
            R="i32",
            EOff="*i64",
            ECount="*i64",
            EAt="*i64",
            EBase="*i64",
        )
        | ({"Live": "*i32"} if live else {}),
        ("B",),
        p,
    )
    # (`major` "pos": tiles are (positions, lanes), the lanes contiguous; "row": a
    # class's rows at its own width)
    lanes, places = (K.cols, K.rows) if major == "pos" else (K.rows, K.cols)
    t = K.sym("Tile") + rid * 3
    a = K.arange(0, T) + pa * T
    b = K.arange(0, T) + pb * T
    z.pre += [
        K.Def("cls", ix(K.load(t))),
        K.Def("first", ix(K.load(t + 1))),
        K.Def("count", ix(K.load(t + 2))),
        K.Def("ca", ix(K.load(K.sym("Col") + K.sym("cls") * K.sym("ClassPad") + a))),
        K.Def("cb", ix(K.load(K.sym("Col") + K.sym("cls") * K.sym("ClassPad") + b))),
        z.kb.row_sum("na", (K.sym("ca") >= 0).to("i32"), axis=0),
        z.kb.row_sum("nb", (K.sym("cb") >= 0).to("i32"), axis=0),
        K.Def("live", upper & (K.sym("na") >= 1) & (K.sym("nb") >= 1)),
        K.Def(
            "steps",
            K.where(K.sym("live"), (K.sym("count") + K.sym("B") - 1) // K.sym("B"), 0),
        ),
        z.kb.zeros("acc", (T, T), p.dot[1]),
        z.kb.zeros("vfold", (T,), p.arithmetic),
    ]
    # (the tile's base and the class's lanes per position, in units of four)
    if major == "pos":
        z.pre += [
            K.Def(
                "eoff",
                ix((K.load(K.sym("EBase") + K.sym("cls")) + K.sym("first")) // 4)
                if (rows or {}).get("EAt") == "base"
                else ix(K.load(K.sym("EAt") + rid)),
            ),
            K.Def("en", ix(K.load(K.sym("ECount") + K.sym("cls")))),
        ]
    # (`vmask`: a position's lanes are zero-padded to four, so the tile mask is uniform
    # over a 16-byte vector and a row tile loads in vectors)
    em = K.sym("em" if vmask else "rm")
    step = [
        K.Def("l", K.arange(0, K.sym("B")) + K.sym("step") * K.sym("B")),
        K.Def("m", K.sym("l") < K.sym("count")),
        K.Def(
            "o",
            ix(
                K.where(K.sym("m"), K.sym("first") + K.sym("l"), 0)
                if (rows or {}).get("Rows") == "identity"
                else K.load(K.sym("Rows") + K.sym("first") + K.sym("l"), K.sym("m"), 0)
            ),
        ),
        K.Def("rm", lanes(K.sym("m"))),
        *(
            [K.Def("em", lanes(K.sym("l") < (K.sym("count") + 3) // 4 * 4))]
            if vmask == 1
            else []
        ),
        *(
            (
                K.Def("ma", em & (places(K.sym("ca")) >= 0)),
                K.Def("mb", em & (places(K.sym("cb")) >= 0)),
            )
            if vmask != 2
            # (2: a class's lanes are zero-padded to whole steps, so a tile load carries
            # its position mask only)
            else (
                K.Def("ma", places(K.sym("ca")) >= 0),
                K.Def("mb", places(K.sym("cb")) >= 0),
            )
        ),
    ]
    row = lanes(K.sym("o"))
    # (the inverse pivot in the walk's own row order: no gather behind the row list)
    if lean == 2:
        scale = z.read("ps", "PS", lanes(K.sym("first") + K.sym("l")), "rm")
    else:
        scale = class_scale(z.read("h", "P", row * 3, "rm"), lean, p.arithmetic)
    at = (
        (
            lambda c: (
                (K.sym("eoff") + places(c).to("i32" if ix32 else "i64") * K.sym("en"))
                * 4
                + lanes(K.sym("l"))
            )
        )
        if major == "pos"
        else (lambda c: lanes(K.sym("rb")) * 4 + places(c))
        if major
        else (lambda c: row * pad + places(c))
    )
    # ("row": a row's base in units of four positions, so a tile load keeps the 16-byte
    # alignment of the padded layout's row*pad)
    if major == "row":
        step.append(K.Def("rb", K.load(K.sym("EAt") + K.sym("o"), K.sym("m"), 0)))
    left = scaled_operand(z.read("a", "E", at(a), "ma"), scale, p.arithmetic)
    right = scaled_operand(
        z.read("b", "E", at(b), "mb"), None if lean else scale, p.arithmetic
    )
    q = scaled_operand(
        z.read("q", "P", row * 3 + 1, "rm"), None if lean else scale, p.arithmetic
    )
    fold = [
        *class_vector(z, left, q, axis=1 if major == "pos" else 0),
        z.kb.tile_accum("vfold", "v", None),
    ]
    # (`once`: a diagonal pair accumulates the unreduced tile and reduces it after its
    # steps: one warp reduce a program, not one a step)
    if once:
        z.pre.append(
            z.kb.zeros(
                "vacc",
                (T, K.sym("B")) if major == "pos" else (K.sym("B"), T),
                p.arithmetic,
            )
        )
        fold = [z.kb.let("rhs", -left * q), z.kb.tile_accum("vacc", "rhs", None)]
    dots = [
        z.kb.let("A", left),
        *class_square(z, "A", -right, p.dot, transpose="b" if major == "pos" else "a"),
    ]
    # (`lean`: the gradient is scattered by diagonal pairs only)
    body = dots + ([z.kb.nest(K.If(K.eq(pa, pb)), fold)] if lean else fold)
    z.kb.binds = {k: replace(v, late=True) for k, v in z.kb.binds.items()}
    z.loops.append(
        z.kb.loop("row steps", K.Loop("step", K.sym("steps")), body, pre=step)
    )
    real = (K.rows(K.sym("ca")) >= 0) & (K.cols(K.sym("cb")) >= 0)
    if once:
        z.body += [
            z.kb.row_sum("v", "vacc", axis=1 if major == "pos" else 0),
            z.kb.tile_accum("vfold", "v", None),
        ]
    z.body += [
        z.kb.tile_atomic(
            "S",
            K.rows(K.sym("ca")) * K.sym("R") + K.cols(K.sym("cb")),
            "acc",
            real & upper,
        ),
        z.kb.tile_atomic(
            "S",
            K.cols(K.sym("cb")) * K.sym("R") + K.rows(K.sym("ca")),
            "acc",
            real & above,
        ),
        z.kb.tile_atomic("V", K.sym("ca"), "vfold", (K.sym("ca") >= 0) & K.eq(pa, pb)),
    ]
    z.outputs.update(("S", "V"))
    z.atomic.update(("S", "V"))
    return z.finish()
