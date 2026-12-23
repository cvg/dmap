# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The keyed lowering's rules: how the keyed kernels compute an elimination whose
observations a join's key splits (its `Form`), and the constants the rules decide by.

    forms(...)  a `Form`, or where a choice is a rule's (rule, its alternatives' forms):
        placement   the schedule's (checked at prepare like a decided one,
        `Form.chosen`:
                    a shared row on one reached row, a frozen block where no reached
                    row has a free component, a block per camera anywhere),
                    else by a rule over the placed block's rows at prepare: one
                    reached row shared; several frozen where the block's own holds
                    hold each whole (the phases' holds are not read), else a block
                    per camera, per image where every view reads a row of its own
        narrow      where a phase holds some of a shared row's columns and not all:
                    every column, or the free ones alone from `THETA_NARROW` lanes x
                    removed columns
        gram        on a class of `TF32X3`: the Gram dot reads tf32x3 from the class's
                    observations (`tf32x3_from`)
    batch(form) the block sets the keyed kernels write of a form's elimination

The constants were measured on one arch (sm_89), so each is its rule's default row. An
arch measured apart adds its own row.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ...errors import Refusal
from ...ir import types
from ...ir.nodes import Path
from .extent import Batch, Slot
from .nodes import Count, Extent, Rule
from .schedule import Gram, Placement

#: a chosen placement prepare holds to its own rule: the count it reads over the
#: placed block's reached rows, the most at which it holds, why it does not
#: past that (the count filled in at prepare) and the change
HELD = {
    Placement.SHARED_ROW: (
        "placed",
        1,
        "the observations reach {} rows of the placed field, and a shared row "
        "holds one row's columns",
        "choose Placement.PER_CAMERA (a block per row), or name no placement "
        "(prepare decides it)",
    ),
    Placement.FROZEN: (
        "freed",
        0,
        "{} rows of the placed field that the observations reach have a "
        "component free in some phase, and a frozen block computes none of "
        "their columns",
        "hold every component of those rows in every phase, or choose "
        "Placement.PER_CAMERA",
    ),
}
#: placement -> how the kernels read the placed block's rows
CAMERA_ROWS = {
    "shared_row": "shared",
    "frozen": "per_view",
    "per_camera": "per_slot",
    "per_image": "per_slot",
}
#: where the measured launch records chose the Gram dot's tf32x3 (the "eliminate"
#: records, sm_89: a paired stage bench per shape and size bucket, held-out cases
#: confirming; a frozen case's eliminate time against ieee): (camera rows, free camera
#: columns, a lane factor) -> the observation buckets (`EDGES`) where its records ran
#: faster than ieee: ETH3D's one shared f (and ETH3D-SLAM's radial f phase, the same
#: key), TUM-cal's frozen shared camera, texturepoor's frozen per-image cameras. Not
#: taken: the free per-image cameras' records (tf32x3 with a rows_first `order` this
#: assembler does not have).
TF32X3 = {
    ("shared", 1, True): "ml",
    ("shared", 0, True): "l",
    ("per_view", 0, True): "l",
}
#: a size bucket's first observation count (the records' buckets)
EDGES = {"s": 0.0, "m": 2e5, "l": 2e6}
#: hoist a subgraph of at least this many operations per observation (the pinhole
#: ray's two differences and two quotients) ...
C_HOIST_OPS = 4
#: narrow from this many lanes x removed rows: every such phase
THETA_NARROW = 1


def tf32x3_from(camera_rows: str, nc: int, lane: bool) -> float | None:
    """The observations from which a class's Gram dot reads tf32x3 (None: never): the
    first of its `TF32X3` buckets, which reach the largest."""
    buckets = TF32X3.get((camera_rows, nc, lane))
    if buckets is None:
        return None
    if not buckets or not "sml".endswith(buckets):
        raise ValueError(f"TF32X3 buckets {buckets!r}: a size and every larger one")
    return EDGES[buckets[0]]


@dataclass(frozen=True)
class Form:
    """How the keyed kernels compute one elimination: its join factor's column-block
    `table` and `coupling`, where the block its slots read through a map is placed,
    the Gram dot's precision, the placed columns computed alone (`()`: every one).
    `chosen`: ((a count, the most at which the choice holds, the `Refusal` past
    it), ...) of the choices the schedule made in a rule's place, which prepare
    checks like a decided one (`receipt.decide`)."""

    table: object
    coupling: object
    placement: Placement
    gram: Gram = Gram.IEEE
    narrow: tuple = ()
    chosen: tuple = field(default=(), compare=False)
    mapped: tuple = ()


def forms(table, c, free: tuple, lanes: Count, obs: Count, schedule, mapped=()):
    """The forms of the elimination a join factor of `table` and coupling `c` gives
    (module docstring): `free` the placed block's free columns in the phase, `lanes`
    and `obs` the eliminated rows and the factor's observations."""
    ex, st = schedule.execution, schedule.storage

    def gram(placement, narrow=()):
        rows = CAMERA_ROWS[placement.value]
        nc = 0 if rows == "per_view" else len(narrow) or c.columns
        first = tf32x3_from(rows, nc, c.lane is not None)
        both = tuple(Form(table, c, placement, g, narrow, chosen, mapped) for g in Gram)
        if ex.gram is not None or first is None:
            return both[ex.gram is Gram.TF32X3]
        return Rule("gram", obs, default=(first,)), both

    def narrowed(placement):
        some = placement is Placement.SHARED_ROW and 0 < len(free) < c.columns
        if not some or ex.narrow is not None:
            return gram(placement, free if some and ex.narrow else ())
        count = Extent.of(lanes) * (c.columns - len(free))
        rule = Rule("narrow", count, default=(THETA_NARROW,))
        return rule, (gram(placement), gram(placement, free))

    chosen = ()
    if c.placed is not None:
        # (a shared row reads the one row of its placed field the block sets reach: a
        # row no observation reads is no second one)
        reads = _batch(table, c), placed(table, c)
        reached = Count("placed", reads)
    if st.placement is not None:
        if c.placed is not None and st.placement in HELD:
            name, most, why, change = HELD[st.placement]
            args = reached.args + (c.placed,) * (name == "freed")
            no = ("setting", "Storage.placement", st.placement.value, why, change)
            chosen = ((Count(name, args), most, Refusal(*no)),)
        return narrowed(st.placement)
    # a count each: the rows reached, those of them that move (a frozen block forced by
    # a replay holds where none does), the views past one per row
    rule = Rule("placement", reached, default=(2,), holds=(1,))
    moves = Count("moving", (*reads, c.placed))
    moving = Rule("moving", moves, default=(1,), holds=(0,))
    shared = Rule("shared", Count("shared", (*reads, _read_at(table, c))), default=(1,))
    per = shared, (narrowed(Placement.PER_IMAGE), narrowed(Placement.PER_CAMERA))
    several = moving, (narrowed(Placement.FROZEN), per)
    return rule, (narrowed(Placement.SHARED_ROW), several)


def placed(table, c) -> tuple:
    """The slots `table` reads the placed field of the coupling `c` through: the
    rows the placement's rule counts (`Layout.placed`)."""
    return _slots(table, lambda b: b.field is c.placed)


def _read_at(table, c) -> tuple:
    """Per slot of `placed(table, c)`, the path to the row its block is read at (the
    block's slot's: a view's; a block at no slot: its own row)."""
    blocks = _blocks(table, lambda b: b.field is c.placed)
    at = {b.at: b.at.path if b.slot is None else b.slot for b in blocks}
    return tuple(at.values())


def batch(form: Form) -> Batch:
    """The block sets the keyed kernels write of `form`'s elimination: one per row of
    its join's key, of every retained block of its table with a column (a slot's, a
    lane's, a derived block's sources; held or not: the kernels compute every column
    of a set and the reduced system masks the held ones), the placed field's padded
    to a class's most."""
    return _batch(form.table, form.coupling, form.mapped)


def _blocks(t, keep, mapped=()) -> list:
    """The blocks of `t` that `keep` takes, expanded unless mapped at a boundary."""
    blocks = [b for s in t.slots for b in s.blocks]
    blocks += [b for x in t.lanes for b in x.blocks]
    mapped = dict(mapped)
    return [
        x
        for b in blocks
        for x in ((b,) if b.at in mapped else b.sources or (b,))
        if keep(x)
    ]


def _slots(t, keep, mapped=()) -> tuple:
    """The blocks of `t` that `keep` takes, as slots at their scheduled boundaries."""
    j, mapped = t.factor.space, dict(mapped)
    via = Path(j, (j.right,))
    slots = (
        Slot(at, via, tuple(range(types.tangent(at.field.type))))
        for b in _blocks(t, keep, mapped)
        if (at := mapped.get(b.at, b.at)) is not None
    )
    return tuple(dict.fromkeys(slots))


def _batch(t, c, mapped=()) -> Batch:
    key = t.factor.space.on[0][1]
    return Batch(
        key, _slots(t, lambda b: b.columns or b.at in dict(mapped), mapped), c.placed
    )
