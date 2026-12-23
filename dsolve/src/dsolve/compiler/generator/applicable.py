# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Applicability tests of the choices: each returns None when the choice applies to the
prepared problem, else the reason in words. Prepare asks them through
`policy.Policy.decide`: a hint that does not apply is refused, a recorded default falls
back to its general form and the reason is kept. The tests take plain facts, so they
run without a problem.

A specialization record (`choices.RECORDS`: a layout, an eliminator) is asked
for by one choice and then tested against the plan's facts by its own test below:
`owned_fold` the owner fold, `walk` the owner walk, `class_major` the class-major
layout. They are asked before anything is allocated or
compiled. A choice of a record the plan has not does not exist for that plan (`absent`,
`foreign`).

A shape class (`shape_class`) is a statement about the plan: each class's test reads
the facts that tell it from the others."""

from __future__ import annotations

from dsolve.compiler.plan.buffers import fits32
from dsolve.ir.nodes import fp32_data

from .card_rows import REQUIRES
from .choices import RECORDS

# A choice that acts only under others: choice -> ((the choice it needs, the value it
# needs or True for "on"), ...). `Policy.cascade` follows it to a fixed point.
NEEDS = {
    "fold.class_reads": (("fold.owner", "eliminated"),),
    "fold.plain_stores": (("fold.class_reads", True),),
    "fold.pair_last": (("fold.class_reads", True),),
    "fold.class_fixed": (("fold.class_reads", True),),
    "fold.pack_tile": (("fold.owner", "eliminated"),),
    "fold.shared_tile": (("fold.owner", "eliminated"),),
    "fold.live_tile": (("fold.shared_tile", True), ("fold.owner", "eliminated")),
    "fold.split_tile": (("fold.shared_tile", True), ("fold.owner", "eliminated")),
    "fold.residual_dot": (("fold.owner", "eliminated"),),
    "fold.cross_first": (("fold.owner", "eliminated"),),
    "fold.uniform_reads": (("fold.class_reads", True),),
    "tables.host": (("fold.class_reads", True),),
    "storage.member_major": (("fold.class_reads", True),),
    "storage.member_fp64": (("storage.member_major", True),),
    # (the general merit reads the original)
    "storage.release_source": (
        ("storage.member_major", True),
        ("fold.live_reads", True),
        ("merit.owner", True),
    ),
    "merit.owner": (("fold.owner", "eliminated"),),
    "backsub.owner": (("fold.class_reads", True),),
    "backsub.contract": (("backsub.owner", True),),
    "backsub.tangent": (("backsub.contract", True),),
    "backsub.step32": (("backsub.owner", True),),
    # (the guard's rule counts no fp32 rounding of the recovery)
    "schur.recover_fp32": (("schur.recover_guard", False),),
    "schur.tile_prefetch": (("schur.compose", "gluon"),),
    "schur.placed_warps": (("schur.compose", "gluon"),),
    "schur.placed_maxnreg": (("schur.compose", "gluon"),),
    "schur.rows_outer": (("schur.ranges", True),),
    "schur.lean": (("schur.ranges", True),),
    "schur.scaled_rows": (("schur.lean", True),),
    "schur.fold_once": (("schur.ranges", True),),
    "schur.live": (("schur.ranges", True),),
    "schur.vector_mask": (("schur.ranges", True), ("fold.plain_stores", True)),
    "schur.address32": (("schur.ranges", True),),
}
# Two choices one plan cannot hold together: (the choice that gives way, the other,
# why).
EXCLUDES = (
    (
        "schur.column_tile",
        "schur.normalize",
        "the normalized class Schur tiles its output by schur.tile and never "
        "reads a column tile",
    ),
    (
        "schur.column_tile",
        "schur.compact_columns",
        "column tiling with the compact columns' side sums is not qualified",
    ),
)
# (every choice `unmet` has a rule for)
RULED = tuple(dict.fromkeys([*NEEDS, *(mine for mine, _, _ in EXCLUDES)]))
# A choice of the common policy that only some stages read: choice -> (the stage kinds
# that read it, in words). A class whose runs on the plan admit none of them does not
# read it: its hint is refused by name once every run is admitted (`Setup.unread`).
READ_BY = {
    "launch.retract_block": (("retract", "sample"), "the generated retraction"),
    "operations[retract].fusion": (("retract", "sample"), "the generated retraction"),
    "operations[stop].fusion": (("stop",), "the generated stop"),
}
# The sections of the elimination's own kernels and tables, and the stage kinds that
# read them: a class whose runs are of other kinds (a refresh, a damp, a stop, a
# retraction) reads the common sections alone, and `schur.products`
ELIMINATION = ("schur", "backsub", "merit", "form")
ELIMINATING = ("linearize", "products", "assemble", "backsub", "evaluate")


# What an applied choice assumes and no test checks yet: `explain` prints it beside the
# choice.
# (the member-major copy is written at each solve that loads its sources,
# `owned.Refresh`: it assumes nothing)
ASSUMES = {}


def active(choices, name):
    return choices.get(name) != choices.general(name)


def turned_off(choices, name):
    """The hint that left `name` at its general value through the needs of the
    defaults in between (each fell back with it), or None: `name` was hinted itself,
    or no hint did it."""
    if name in choices.hints:
        return None
    for need, value in NEEDS[name] if name in NEEDS else ():
        if not (active(choices, need) if value is True else choices.get(need) == value):
            return need if need in choices.hints else turned_off(choices, need)
    for mine, other, _ in EXCLUDES:
        if mine == name and active(choices, other) and other in choices.hints:
            return other
    return None


def unmet(choices, name):
    """The first need of an active choice that is not met, in words, or None."""
    for need, value in NEEDS[name] if name in NEEDS else ():
        if not (active(choices, need) if value is True else choices.get(need) == value):
            return f"needs {need}" + ("" if value is True else f" = {value}")
    for mine, other, why in EXCLUDES:
        if mine == name and active(choices, other):
            return f"not with {other}: {why}"


def holds(choices, name) -> bool:
    """Whether `name` is on through its needs (`Policy.cascade`'s, on a record)."""
    if not active(choices, name) or unmet(choices, name) is not None:
        return False
    needs = NEEDS[name] if name in NEEDS else ()
    return all(holds(choices, n) for n, v in needs if v is True)


def absent(choices, record):
    """Why a plan with these choices has no such specialization record, or None when
    they ask for one."""
    if choices.selects(record):
        return None
    r = RECORDS[record]
    return (
        f"the plan has no {record!r} record ({r.what}): {r.asks[0]} is "
        f"{choices.get(r.asks[0])!r}"
    )


def foreign(choices):
    """The active choices of the records these choices do not ask for: [(choice, why its
    record is absent)]."""
    return [
        (name, absent(choices, record))
        for record, r in RECORDS.items()
        if not choices.selects(record)
        for name in r.choices
        if active(choices, name)
    ]


def shape_class(
    shape, products, pivot_width, form, factors, free_shared, *, sized=True
):
    """`launch.shape`: a shape class's recorded defaults and card numbers are
    measurements of plans of the class. `factors`: the factors on the pivot.
    `free_shared`: the reduced fields of one row with a free column (a shared row an
    observation may read twice). What the class requires is its record's
    (`card_rows.REQUIRES`): two classes of one products and pivot tell their plans
    apart by `plain`, one factor on the pivot and no free shared row."""
    need = REQUIRES[shape]
    if need.ragged:
        return (
            None
            if form.packed and form.ragged
            else "the plan stores no packed ragged blocks"
        )
    want, scalar = need.products, need.pivot == 1
    if products != want:
        return f"the class has schur.products = {want}, the plan {products}"
    if scalar and pivot_width != 1:
        return f"the pivot is {pivot_width} wide: the class is of scalar pivots"
    if not scalar and pivot_width == 1:
        return "the pivot is scalar: the class is of pivots wider than one"
    plain = factors == 1 and not free_shared
    if need.plain and not plain:
        if not sized:  # Shared rows are only possibilities until a scene is bound.
            return "requires one factor per pivot and no free shared variable"
        has = f"{factors} factors on the pivot" if factors != 1 else "one factor"
        free = f", free shared rows of {', '.join(free_shared)}" * bool(free_shared)
        return (
            f"the plan has {has}{free}: the class is of one factor on the pivot "
            f"and no free shared row ({need.other} holds the others)"
        )
    if need.plain is False and plain:
        return (
            "the plan has one factor on the pivot and no free shared row: that "
            f"is the class {need.other}"
        )


def below31(what, entries):
    if not fits32(0, entries):
        return f"{what}: {entries} entries pass 2^31"


def owned_fold(products, pivot_width, one_row, fan_in, class_reads, *, partial=False):
    """`fold.owner = eliminated`. `one_row`: every observation reads one eliminated row.
    `fan_in`: (least, most) observations of an eliminated row."""
    if products != "class":
        return f"needs class rows (schur.products = class, not {products})"
    if pivot_width != 1:
        return f"the pivot is {pivot_width} wide: the owner fold reduces scalar pivots"
    if not one_row:
        return "an observation reads more than one eliminated row"
    if fan_in[0] == 0 and not partial:
        return "an eliminated row has no observation"
    if fan_in[0] != fan_in[1] and not class_reads:
        return (
            f"the fan-in is ragged ({fan_in[0]} to {fan_in[1]}): needs fold.class_reads"
        )


def owned_adds(packed, adds):
    """An owner fold that adds (`owned._places`) addresses each member's entry."""
    if packed and adds:
        return f"the owner fold adds in columns {adds}: packed rows address a row once"


def pack_tile(products, arithmetics, gradient_apart, column_tile):
    """`fold.pack_tile`. `arithmetics`: each factor's fold arithmetic. Inert when no
    factor reads a reduced row twice."""
    if products != "class":
        return f"needs class rows (schur.products = class, not {products})"
    if any(a != "f32" for a in arithmetics):
        return (
            "a factor folds in fp64: a column read twice is folded in fp32 "
            "arithmetic only"
        )
    if gradient_apart:
        return "the gradient apart addresses the unpacked tile (fold.gradient_apart)"
    if column_tile:
        return "column tiles address the unpacked tile (fold.column_tile)"


def pack_tile_order(factor, folded, width):
    """`fold.pack_tile`, a factor at a time. `folded`: its folded columns of `width`.
    The packed tile keeps the columns in their order, so the folded ones are its
    last."""
    if sorted(folded) != list(range(width - len(folded), width)):
        return (
            f"{factor}: the folded column {min(folded)} comes before a column the "
            "tile keeps: the packed tile keeps the columns in their order"
        )


def shared_tile(products, dots):
    """`fold.shared_tile`. `dots`: each factor's fold dot. A factor whose dot is scalar
    folds no tile and is left as it is."""
    if products != "class":
        return f"needs class rows (schur.products = class, not {products})"
    if all(d == "scalar" for d in dots):
        return "no factor folds a Gram tile (every fold dot is scalar)"


def residual_dot(products, dots, gradient_apart, column_tile, destination):
    """`fold.residual_dot`. `dots`: each factor's fold dot (kind, operand type). A
    factor whose dot is scalar, or whose kept columns fill no tile
    (`residual_dot_width`), keeps the joined tile."""
    if products != "class":
        return f"needs class rows (schur.products = class, not {products})"
    if destination != "dense":
        return f"needs the dense destination, not {destination}"
    if gradient_apart:
        return "the scalar gradient is already apart (fold.gradient_apart)"
    if column_tile:
        return "column tiles address the joined tile (fold.column_tile)"
    if any(dtype != "f32" for kind, dtype in dots if kind != "scalar"):
        return "the residual dot needs fp32 weighted dot operands"
    if all(kind == "scalar" for kind, _ in dots):
        return "no factor folds a Gram tile (every fold dot is scalar)"


def residual_dot_width(kept, dot):
    """`fold.residual_dot` on one factor's fold: its `kept` columns fill a tile of
    their own, a power of two of at least 16, under a dot that is not scalar. The width
    measured is 16 (the card rows of fold facts, `card_rows`)."""
    if dot[0] == "scalar":
        return "the factor's fold dot is scalar: no Gram tile"
    if kept < 16 or kept & (kept - 1):
        return f"its {kept} kept columns fill no tile of their own (16, 32, ...)"


def gram_tile(dot):
    """A choice of one factor's Gram tile (`fold.live_tile`): its fold dot is not
    scalar."""
    if dot[0] == "scalar":
        return "the factor's fold dot is scalar: no Gram tile"


def cross_first(choices, dot):
    """`fold.cross_first` on one factor's fold (`choices`: the fold's own): the pivot
    and cross products before a Gram tile, the residual dot's or, by a hint alone, the
    joined one (the measured default is the former)."""
    if not choices.fold.residual_dot and "fold.cross_first" not in choices.hints:
        return (
            "a joined Gram tile takes it by a hint alone (measured: the residual dot)"
        )
    return gram_tile(dot)


def split_dot(dot):
    """`fold.split_tile` on one factor's fold: its Gram tile is formed of fp32 dot
    operands (the halves are fp32 tiles)."""
    if dot[0] == "scalar":
        return "the factor's fold dot is scalar: no Gram tile"
    if dot[1] != "f32":
        return f"the halves are fp32 tiles, the fold's dot operands are {dot[1]}"


def split_halves(stable, others, residual_dot, composed):
    """`fold.split_tile` on one owner fold of `stable` stable columns of its tile and
    `others` other ones (the residual among them): each half fits 16 columns, and the
    tile is the joined Gram a member adds through its readers."""
    if residual_dot:
        return "the residual's own dot already splits the tile (fold.residual_dot)"
    if composed:
        return "the composed fold places its own tile (schur.compose)"
    if stable + others <= 16:
        return f"its {stable + others} columns fill one tile of 16: no narrower half"
    if not stable or not others:
        return f"a half is empty ({stable} stable columns, {others} others)"
    if stable > 16 or others > 16:
        return f"{stable} stable columns and {others} others: a half fits 16 at most"


#: the choices of a factor's Gram tile, tested on each fold (`fold_tests`)
TILES = ("fold.residual_dot", "fold.cross_first", "fold.live_tile")


def fold_tests(tests, kept, dot):
    """{choice: why, None, or a function of the fold's record to either} of one
    factor's fold (`policy.Policy.fold`): the node's `tests` of each of `TILES`, else
    the fold's own, of its `kept` columns and its `dot`."""
    out = {name: tests[name] for name in TILES}
    out["fold.residual_dot"] = out["fold.residual_dot"] or residual_dot_width(kept, dot)
    out["fold.live_tile"] = out["fold.live_tile"] or gram_tile(dot)
    # (not one of `TILES`: the split addresses any destination through its readers)
    out["fold.split_tile"] = split_dot(dot)
    out["fold.cross_first"] = out["fold.cross_first"] or (
        lambda fold: cross_first(fold, dot)
    )
    return out


def uniform_reads(rows):
    """`fold.uniform_reads`. `rows`: the rows of each gathered field. A field of one row
    is read at that row by every observation: nothing to prove on the incidence."""
    if 1 not in rows:
        return f"no gathered field holds one row (the fewest: {min(rows, default=0)})"


def tangent_backsub(crossed, hooks):
    """`backsub.tangent`. `crossed`: as `owner_backsub`. `hooks`: the hooks that rewrite
    a kernel's roots by their layout (the read lowering, the precision boundaries): the
    tangent rows are roots they do not know."""
    if not crossed:
        return "no factor on the pivot holds a cross column: there is no E dx to form"
    if hooks:
        return (
            f"a hook rewrites the kernel's roots by their layout ({', '.join(hooks)})"
        )


def data_rounded(rounds, factors):
    """A class whose kernels round data to fp32 (`rounds`: `Choices.rounds_data`)
    serves only factors that state `fp32_data`. Another factor is served by a class
    that keeps its data in fp64 (the general class)."""
    if rounds:
        for f in factors:
            if not fp32_data(f):
                return f"factor {f.label or 'unnamed'!r} does not state fp32_data"


def owner_precision(operations, factors=()):
    """Regenerated rows enter the owner walk without a cast."""
    for k, p in enumerate(operations):
        if p.expression not in (None, p.arithmetic):
            name = f"factor {factors[k].label!r}" if factors else "a factor"
            return (
                f"{name} uses {p.expression} over {p.arithmetic} arithmetic, "
                "but the owner walk needs matching precisions"
            )


def owner_backsub(crossed, arithmetic, fused_retract):
    """Check `backsub.owner` against the fold precisions of the crossed factors.

    Each factor regenerates its rows and adds E dx to the running sum in the
    eliminated step. The last factor divides by the damped pivot. These operations
    inherit each fold's arithmetic, so a double walk needs every contributing
    fold and the solved step in double precision.
    """
    if not crossed:
        return "no factor on the pivot holds a cross column: there is no E dx to walk"
    if why := owner_precision(crossed):
        return why
    if arithmetic == "f64":
        if any(p.arithmetic != "f64" for p in crossed):
            return "the f64 owner walk needs f64 arithmetic on every crossed factor"
    elif arithmetic != "f32":
        return f"unsupported owner walk arithmetic {arithmetic}"
    if fused_retract:
        return (
            "the retraction is fused into the back-substitution kernel "
            "(launch.fuse_retract)"
        )


def step32(backsub):
    """Check `backsub.step32` for an owner walk."""
    if backsub == "f64":
        return "the f64 owner walk needs the full solved step without fp32 rounding"


def scaled_rows(backsub, schur):
    """Check `schur.scaled_rows` for an owner walk.

    `launch.walk` stages fp32 scales even for double pivots. The lean walk
    can take the reciprocal in Schur arithmetic (`schur.class_scale`).
    """
    if backsub == schur == "f64":
        return "the f64 owner walk needs the inverse pivot without fp32 rounding"


def walk(pivot_width, normalize, vectors, upstream, tile):
    """`schur.ranges`: the owner walk needs the output tile of the normalized scalar
    class Schur."""
    if pivot_width != 1:
        return f"the pivot is {pivot_width} wide: the walk reduces scalar pivots"
    if not normalize:
        return "needs schur.normalize"
    if vectors:
        return f"the class has vector positions {tuple(vectors)} (schur.vector_width)"
    if upstream:
        return "the rows are normalized upstream (schur.upstream)"
    if not tile:
        return "needs an output tile (schur.tile)"


def inputs32(arithmetic, boundaries):
    if arithmetic != "f32":
        return (
            f"the fold's expression works in {arithmetic}: fp32 input tables are "
            "bit-equal only when every input is cast to fp32 at its read"
        )
    if boundaries:
        return "the fold has precision boundaries: an input is read in fp64 somewhere"


def class_major(layout, walking, owner_backsub):
    """`form.layout` classpos or classrow: class-major cross rows at the class's own
    width."""
    if layout not in ("classpos", "classrow"):
        return None
    if not walking:
        return "class-major rows are read by the owner walk only (schur.ranges)"
    if not owner_backsub:
        return (
            "the general back-substitution reads padded class rows: needs backsub.owner"
        )


def vector_mask(layout):
    if layout != "classpos":
        return (
            "needs class-major rows zero-padded to four lanes (form.layout = "
            f"classpos, not {layout})"
        )


def walk32(layout, entries, pivots):
    if layout != "classpos":
        return f"needs class-major rows (form.layout = classpos, not {layout})"
    return below31("the cross rows", entries) or below31("the pivot rows", pivots)


def row_pad(pad, masked):
    if pad % 4:
        return f"{pad} is not a multiple of four"
    if pad != 4 and not masked:
        return "a pad above four is used by the vector row mask (schur.vector_mask)"


def affine_places(consecutive):
    if not consecutive:
        return "a block's places are not consecutive from its first one"


def member_major(affine):
    if affine not in (True, "start"):
        return "an owner's members are not contiguous in the input"


def release_source(outside):
    if outside:
        return f"input {outside[0]} is read outside a member loop"


def scalar_pivot(width):
    """`schur.normalize` and `schur.vector_width`: the normalized class Schur and its
    vector positions reduce scalar pivots."""
    if width != 1:
        return f"the pivot is {width} wide: the normalized class Schur is scalar"


def uniform_vectors(vectors):
    """`schur.vector_width`. `vectors`: a row a class, its columns that are vector
    positions. One kernel serves every class: they are the same columns in each."""
    if not (vectors == vectors[:1]).all():
        return "the classes hold their vector positions at different columns"


def fold_tile(column_tile, pad, owner):
    """`fold.column_tile`: its tiles cover the padded row, and under the owner fold,
    whose accumulators hold the whole row, one tile is the row (a narrower one is not
    built)."""
    if column_tile > pad or pad % column_tile:
        return f"{column_tile}-wide column tiles do not cover the {pad}-wide row"
    if owner and column_tile < pad:
        return (
            f"the owner fold sums the whole {pad}-wide row: a {column_tile}-wide "
            "column tile is not built"
        )


def shared_sums(holders):
    if holders != 1:
        return (
            f"{holders} factors hold class sums: the walk shares the storage of "
            "exactly one"
        )


__all__ = [
    "ASSUMES",
    "EXCLUDES",
    "NEEDS",
    "RULED",
    "absent",
    "active",
    "foreign",
    "holds",
    "shape_class",
    "turned_off",
    "unmet",
]
