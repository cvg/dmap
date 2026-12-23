# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The measurements of the shape classes, as data: the card table and each class's
recorded defaults. Data alone: `cards` reads it.

    CardRow(arch, stack, shape, numbers, on, where=())
        arch       the GPU architecture it was measured on; a row of another
                   architecture never applies
        stack      the compiler stack, (torch, Triton) as major.minor. A stack with no
                   row on the architecture runs with the reference stack's (`STACK`)
        shape      the shape class (`applicable.shape_class`)
        numbers    {choice: value}: the card choices the class runs with there
        on         the card and what was solved
        where      () for the class, else ((fact, least, most), ...): the facts of a
                   phase or fold the row was measured on, each bound inclusive or
                   None. A phase's "pivot_rows" counts its largest pivot field.
                   A fold's "free_columns" count the factor's reduced columns,
                   "kept_columns" the columns its tile keeps
                   (`fold.pack_tile`). A placed bucket's "views" its admitted
                   view count (`cards.placed`)
    ROWS       the card table
    TEXTS      per shape class, its kernels' reference texts: (kernel, digest) of each
               reference row of its recorded configuration (the text proof's rows, the
               digest of their recorded normal form), part of its version
    RECORDED   per shape class, its recorded defaults: the techniques of the class's
               measured implementation. Defaults, never hints: one that does not apply
               to a problem falls back to its general form
    MEASURED_ON  per shape class, the record its card rows and recorded defaults were
               measured on: (its choices by name, its operations' types in the record's
               order). An operation's "stored": the names it stores in fp32, its other
               fields `choices.OperationPrecision`'s

The classes. "dense1": one scalar pivot an owner, class rows, the owner walk, one factor
on the pivot and no free shared row. "dense1p": the same with a second factor on the
pivot or free one-wide shared rows an observation may read twice. "ragged1": packed
ragged cross blocks, the products contracted into the reduced blocks, the block step.
"wide1": class rows with a pivot wider than one, the class Schur in its general form (no
card row).
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class CardRow:
    arch: str
    stack: tuple
    shape: str
    numbers: dict
    on: str
    where: tuple = ()


#: the reference stack: a stack with no row of its own runs with these (`cards.serving`)
STACK = ("2.14", "3.8")
#: the dense depth classes' numbers: one launch selection, on both cards
_DENSE1 = {
    "schur.ranges": 8,
    "schur.rows": 32,
    "schur.tile": 16,
    "schur.row_pad": 32,
    "fold.rows": 32,
    "launch.warps": 1,
    "schur.warps": 1,
    "schur.stages": 1,
    "schur.maxnreg": 168,
    "fold.maxnreg": 144,
}
_RAGGED1 = {"fold.observation_block": 64}
# (the fold of more than 16 free columns: the class's register cap was measured on folds
# of 14 at most, and two poses with f, cx, cy, k1 read twice, 20 columns, spill under
# it. Every such fold but the one measured at 18 free and 15 kept columns, in boxes
# that do not overlap)
_WIDE = (
    (("free_columns", 17, 17),),
    (("free_columns", 18, 18), ("kept_columns", 0, 14)),
    (("free_columns", 18, 18), ("kept_columns", 16, None)),
    (("free_columns", 19, None),),
)

ROWS = (
    CardRow(
        "sm_89",
        STACK,
        "dense1",
        _DENSE1,
        "RTX 4090: ETH3D SLAM einstein_1, full grid",
    ),
    CardRow(
        "sm_120",
        STACK,
        "dense1",
        _DENSE1,
        "RTX 5090: ETH3D SLAM table_7, full grid",
    ),
    CardRow(
        "sm_120",
        STACK,
        "dense1p",
        _DENSE1,
        "RTX 5090: ETH3D SLAM plant_1, einstein_1 and table_7, full grid",
    ),
    CardRow(
        "sm_120",
        STACK,
        "dense1p",
        {"schur.ranges": 16, "launch.retract_block": 32},
        "RTX 5090: ETH3D scenes up to 1,784,640 pivots",
        (("pivot_rows", 81921, 1784640),),
    ),
    CardRow(
        "sm_120",
        STACK,
        "dense1p",
        {"schur.ranges": 64, "launch.retract_block": 32},
        "RTX 5090: five-view scenes of 81,920 pivots",
        (("pivot_rows", 81920, 81920),),
    ),
    CardRow(
        "sm_120",
        STACK,
        "dense1p",
        {"fold.rows": 64, "fold.maxnreg": 255},
        "RTX 5090: ETH3D and Eyeful Tower scenes, shared cameras",
        (
            ("free_columns", 14, 14),
            ("kept_columns", 13, 13),
            ("pivot_rows", 113568, 4850976),
        ),
    ),
    CardRow(
        "sm_120",
        STACK,
        "dense1p",
        {"fold.rows": 64, "fold.maxnreg": 255},
        "RTX 5090: five-view and calibrated TUM scenes",
        (
            ("free_columns", 12, 12),
            ("kept_columns", 12, 12),
            ("pivot_rows", 81920, 5884480),
        ),
    ),
    CardRow(
        "sm_89",
        STACK,
        "dense1p",
        _DENSE1,
        "RTX 4090: ETH3D SLAM plant_1, full grid",
    ),
    CardRow(
        "sm_89",
        STACK,
        "ragged1",
        _RAGGED1,
        "RTX 4090: BAL 356, 1.26 M observations",
    ),
    CardRow(
        "sm_120",
        STACK,
        "ragged1",
        _RAGGED1,
        "RTX 5090: BAL 356, 1.26 M observations",
    ),
    CardRow(
        "sm_120",
        STACK,
        "dense1p",
        {"fold.maxnreg": 255},
        "RTX 5090: TUM desk and teddy, full grid, phase 2",
        _WIDE[0],
    ),
    CardRow(
        "sm_89",
        STACK,
        "dense1p",
        {"fold.maxnreg": 255},
        "RTX 4090: TUM desk, stride 4, phase 2",
        _WIDE[0],
    ),
    CardRow(
        "sm_120",
        STACK,
        "dense1p",
        {"fold.keep_cost": True},
        "RTX 5090: TUM desk, full grid",
        (("free_columns", 20, 20), ("kept_columns", 16, 16)),
    ),
    # (the same fold at 16 kept columns: the residual apart leaves the tile 16 wide,
    # not 32, and the cross terms first take the pivot's columns off its live range,
    # which ends the spills. At 18 free and 15 kept columns the joined tile fits 16
    # already)
    CardRow(
        "sm_89",
        STACK,
        "dense1p",
        {"fold.residual_dot": True, "fold.cross_first": True},
        "RTX 4090: TUM desk, stride 4, phase 2",
        (("free_columns", 17, None), ("kept_columns", 16, 16)),
    ),
    CardRow(
        "sm_120",
        STACK,
        "dense1p",
        {"fold.residual_dot": True, "fold.cross_first": True},
        "RTX 5090: TUM teddy and desk, full grid, phase 2",
        (("free_columns", 20, 20), ("kept_columns", 16, 16)),
    ),
    CardRow(
        "sm_120",
        STACK,
        "dense1p",
        {"launch.warps": 1, "fold.maxnreg": 160},
        "RTX 5090: ETH3D SLAM einstein_1, plant_1 and table_7, phase 2",
        (("free_columns", 18, 18), ("kept_columns", 15, 15)),
    ),
    CardRow(
        "sm_89",
        STACK,
        "dense1p",
        {"launch.warps": 1, "fold.maxnreg": 144},
        "RTX 4090: ETH3D SLAM plant_1, full grid, phase 2",
        (("free_columns", 18, 18), ("kept_columns", 15, 15)),
    ),
    # (the fold of 16 free and 16 kept columns, two poses with f and k1 read twice while
    # cx and cy are held: the residual makes it 17 wide, the tile splits, and under the
    # class's cap it spills twice as much as at 255. Measured on the Eyeful apartment's
    # phase 1: a fold launch 3.1 times as long, the iteration 2.2 times)
    CardRow(
        "sm_89",
        STACK,
        "dense1p",
        {"fold.maxnreg": 255},
        "RTX 4090: Eyeful apartment, 600 views, phase 1, against cap 144",
        (("free_columns", 16, 16), ("kept_columns", 16, 16)),
    ),
    CardRow(
        "sm_120",
        STACK,
        "dense1p",
        {"fold.maxnreg": 255},
        "RTX 5090: Eyeful apartment, 2,240 views, phase 1, against cap 144",
        (("free_columns", 16, 16), ("kept_columns", 16, 16)),
    ),
)
# (a row of the first wide box holds on the others: `_WIDE`)
ROWS += tuple(
    replace(r, where=w) for r in ROWS if r.where == _WIDE[0] for w in _WIDE[1:]
)
_SOLVED = "ETH3D courtyard, ETH3D SLAM plant_1 and TUM 360"
# (the H100 runs the dense classes at the RTX 4090's numbers, which serve there against
# the general values. The fold of 16 free and 16 kept columns came after that whole
# solve: the H100 inherits its row unmeasured)
_FOLD16 = (("free_columns", 16, 16), ("kept_columns", 16, 16))
_INHERITED = "inherited without an H100 measurement (OBSPH1, 2026-12-19)"
ROWS += tuple(
    replace(
        r,
        arch="sm_90",
        on="GH200 (H100) at the RTX 4090's numbers: "
        + (_INHERITED if (r.shape, r.where) == ("dense1p", _FOLD16) else _SOLVED),
    )
    for r in ROWS
    if r.arch == "sm_89" and r.shape in ("dense1", "dense1p")
)
# The generated fold's placed buckets (`setup.placed_ranges`) by admitted view count:
# (views, warps, register cap). Of a count with no row the general placement. The RTX
# 5090 takes the RTX 4090's rows
_PLACED = {
    "sm_89": ((8, 8, 128), (10, 4, 255), (11, 4, 255), (12, 4, 255), (17, 8, 255)),
    "sm_90": ((8, 4, 128), (10, 4, 255), (11, 4, 168), (12, 4, 168), (17, 4, 168)),
}
_PLACED = {a: (*rows, (29, 8, 255)) for a, rows in _PLACED.items()}
_PLACED_ON = {"sm_89": "RTX 4090", "sm_120": "RTX 5090", "sm_90": "GH200 (H100)"}
ROWS += tuple(
    CardRow(
        arch,
        STACK,
        shape,
        {"schur.placed_warps": warps, "schur.placed_maxnreg": registers},
        f"{card}: {_SOLVED}",
        (("views", views, views),),
    )
    for arch, card in _PLACED_ON.items()
    for views, warps, registers in _PLACED["sm_89" if arch == "sm_120" else arch]
    for shape in ("dense1", "dense1p")
)


@dataclass(frozen=True)
class Requires:
    """A shape class's structural requirement of a plan (`applicable.shape_class`):
    its `schur.products`, its pivot's width (1: scalar, 0: wider than one), whether it
    has one factor on the pivot and no free shared row (`plain`, None: either way) and
    the class that holds the plans `plain` refuses (`other`); `ragged`: a plan storing
    packed ragged blocks, nothing else read."""

    products: str = ""
    pivot: int = 1
    plain: bool | None = None
    other: str = ""
    ragged: bool = False


#: each shape class's requirement, read before its recorded defaults (`RECORDED`)
REQUIRES = {
    "dense1": Requires("class", plain=True, other="dense1p"),
    "dense1p": Requires("class", plain=False, other="dense1"),
    "wide1": Requires("class", pivot=0),
    "ragged1": Requires(ragged=True),
}

# A shape class is a statement about the plan (`applicable.shape_class`): a plan outside
# the class it is given is refused. The recorded defaults of a shape class: the
# techniques of its measured implementation. They are defaults, not hints: one that does
# not apply to a problem falls back to its general form.
RECORDED = {
    "dense1": {
        "launch.device_scalars": True,
        "fold.owner": "eliminated",
        "fold.class_reads": True,
        "fold.plain_stores": True,
        "fold.class_fixed": True,
        "fold.affine_places": True,
        "fold.address32": 2,
        "fold.edge_classes": True,
        "fold.block_costs": True,
        "fold.live_reads": True,
        "schur.rows_outer": True,
        "schur.lean": True,
        "schur.scaled_rows": True,
        "schur.vector_mask": True,
        "schur.fold_once": True,
        "schur.live": True,
        # (a block at its type's tangent in every phase: one E, a camera's own width)
        "schur.compact_columns": True,
        "backsub.owner": True,
        "backsub.contract": True,
        "backsub.step32": True,
        "merit.owner": True,
        "storage.member_major": True,
        "storage.release_source": True,
        "storage.typed": True,
        "storage.compact_inputs": True,
        "tables.host": True,
        "tables.narrow": True,
        "tables.shared": True,
        "tables.preserve_keys": True,
        "form.layout": "classpos",
    },
    "ragged1": {
        "schur.pair_order": "column",
        "fold.index32": True,
        "backsub.rebase": True,
        "backsub.fold_constant": True,
        "backsub.step_columns": True,
    },
    "wide1": {
        "schur.products": "class",
        "form.layout": "class",
        "form.solve": "inverse",
        "form.row": "grid",
        "form.own": "atomic",
        "form.index": "i64",
        "form.lower": False,
    },
}

# (dense1's techniques, and what the second factor and the free shared rows add: a
# column folded into another leaves the fold's tile, one register tile for the members'
# Gram, no vector positions in the walk: the free rows are one wide)
RECORDED["dense1p"] = RECORDED["dense1"] | {
    "schur.vector_width": 0,
    "fold.pack_tile": True,
    "fold.shared_tile": True,
    "fold.split_tile": True,
    "fold.uniform_reads": True,
    "backsub.tangent": True,
    "storage.shared_lifetimes": True,
}
# (class rows, the fold's hoists, fused multiply-adds, a walk of 16 rows over normalized
# class rows with one-wide vector positions. Every read, partial and sum of the fold in
# fp32, the first factor's sums class-local. The pivot, the step and the merit in fp32.
# The walk's sums class-local in fp32, its dots tf32x3)
_READS = "V0 V1 V2 V3 V4 V5 V6 V7 V8 V9 H0 H1 H2 H3"
_PIVOT = "Own P Inv E Scale"
_F32 = {"arithmetic": "f32", "partial": "f32"}
MEASURED_ON = {
    "dense1": (
        {
            "form.layout": "class",
            "schur.products": "class",
            "fold.hoists": True,
            "launch.fp_fusion": True,
            "schur.rows": 16,
            "schur.normalize": True,
            "schur.vector_width": 1,
        },
        (
            ("refresh", {"stored": "Out"}),
            (
                "linearize:0",
                {
                    "stored": f"{_READS} {_PIVOT} S Raw Diag",
                    **_F32,
                    "dot": ("ieee", "f32"),
                    "shared": "f32",
                    "scope": "class",
                },
            ),
            (
                "linearize:1",
                {"stored": f"{_READS} {_PIVOT}", **_F32, "dot": ("scalar", "f32")},
            ),
            ("pivot", {"stored": _PIVOT, "arithmetic": "f32"}),
            ("stop_eliminated", {"stored": "G", "arithmetic": "f32"}),
            (
                "schur",
                {
                    "stored": f"{_PIVOT} S V",
                    **_F32,
                    "dot": ("tf32x3", "f32"),
                    "shared": "f32",
                    "scope": "class",
                },
            ),
            ("backsub", {"stored": _PIVOT, **_F32}),
            ("merit", {"stored": _READS, **_F32, "expression": "f32"}),
            ("linearize", {"stored": "", "expression": "f32"}),
        ),
    ),
}

MEASURED_ON["dense1p"] = MEASURED_ON["dense1"]
# (fp64. Its kernels run a warp per 32 lanes of their block, `launch.warps` None, faster
# on the RTX 5090 than the general 4)
MEASURED_ON["ragged1"] = (
    {
        "schur.products": "destination",
        "form.layout": "pos",
        "form.solve": "sqrt",
        "form.row": "walk",
        "form.own": "proved",
        "form.index": "i32",
        "form.gradient": "contract",
        "form.packed": True,
        "form.ragged": True,
        "form.backsub": "block",
        "fold.block": 64,
        "launch.fp_fusion": True,
        "launch.warps": None,
    },
    (),
)

#: (dense1's record with the general card values, on sm_89 and on sm_120)
TEXTS = {
    "dense1": (
        ("gen_class_merge", "71194e747d88d297"),
        ("gen_class_merge", "a6733578a0bb364c"),
        ("gen_class_schur_walk", "c699cbfc736b96d9"),
        ("gen_damp", "becb55255b27b8bd"),
        ("gen_merit", "e8c50dad067124ac"),
        ("gen_observation", "dd0cfbde999a756b"),
        ("gen_owned_backsub", "5cbd90fc99d9ea6a"),
        ("gen_pivot", "25ccdeacf1e4efec"),
        ("gen_refresh", "0f8fbade9bd7a420"),
        ("gen_refresh", "5d8aa9c33a869923"),
    ),
    # (a two-phase dense problem's phases, together and alone, with the general card
    # values and on sm_120)
    "dense1p": (
        ("gen_class_merge", "71194e747d88d297"),
        ("gen_class_merge", "a6733578a0bb364c"),
        ("gen_class_schur", "a8f4d084793faac8"),
        ("gen_class_schur_walk", "c699cbfc736b96d9"),
        ("gen_damp", "f7627f62de418f4f"),
        ("gen_merit", "36336248517384a6"),
        ("gen_merit", "bba101cdaa5b92eb"),
        ("gen_observation", "1535e441e2017715"),
        ("gen_observation", "214792ce26d1683b"),
        ("gen_observation", "963a50ed3059aa39"),
        ("gen_observation", "bd306641293b8c00"),
        ("gen_observation", "dee598c4ac586ef1"),
        ("gen_observation", "e927723bca55a303"),
        ("gen_owned_backsub", "188f1f2e4ef42011"),
        ("gen_owned_backsub", "56a3e7af001ad9ad"),
        ("gen_owned_backsub", "a356500a9b3af663"),
        ("gen_pivot", "ac996c18d44c7b89"),
        ("gen_pivot", "fbf36c73b7e7c482"),
        ("gen_refresh", "4e5198f216e5d801"),
        ("gen_refresh", "eac8a1028022d417"),
    ),
    # (its recorded form's contraction of blocks 3x3, 6x3 and 6x6 and its cross kernel,
    # a pivot of 3)
    "ragged1": (
        ("gen_contract", "439b87ab1a7c3f98"),
        ("gen_contract", "656de09e7c899029"),
        ("gen_contract", "becab435853167c1"),
        ("gen_cross", "3f8120669547092d"),
    ),
}

__all__ = ["MEASURED_ON", "RECORDED", "REQUIRES", "ROWS", "TEXTS", "CardRow"]
__all__ += ["Requires"]
