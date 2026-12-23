# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The choices of a generated implementation for one prepared problem: one section a
plan node or pipeline, plus storage, tables and launch. Nothing here names a problem
family.

Every choice belongs to one record (`RECORDS`). "policy" is common to every elimination:
launch, tables, storage, the kernels' common options and the choices that ask for a
specialization. A specialization record is a layout or an eliminator that a
plan has or has not: its choices exist only in a plan that has it. Prepare settles the
records from the plan's facts before anything is allocated or compiled
(`applicable`, `policy.Policy`).

A field is declared with `choice` and named by what it decides:
  decides   one sentence, printed by `Policy.explain`
  accuracy  its effect on the result (`ACCURACY`)
  domain    its values (`Domain`), admitted wherever a section is made: a record holds
            no other value, whatever its source (a hint, a card row, a recorded default)
  card      a number measured per GPU architecture, compiler stack and shape class.
            Unset, it comes from the card table (`cards.card`) when `launch.shape` names
            a shape class, else it keeps the field's general value
A field the caller sets is an optimizer hint (`Choices.hints`), whatever its value:
prepare refuses a hint that does not apply (`refuse`). A recorded default that does not
apply falls back to the general form and its reason is kept.

An operation's types (`OperationPrecision`) are named by the operation (`OPERATIONS`,
one factor's fold "linearize:<k>") and by the stored name (`STORED_NAMES`: a kernel's
buffer parameter, a gathered input `V<i>`, a hoisted read `H<i>`). A name outside them
is refused by name where the record is made and where it is read: an operation or a
stored name the record leaves out is at its general type, `GENERAL`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from types import FunctionType

import numpy as np

from ... import expr as ex
from ...errors import Refusal, Refused
from ...geometry import LogInvDepth
from ...ir import types
from ...ir.residual import content
from dsolve.compiler.kernel import ir as K

ACCURACY = {
    "bits": "equal bit for bit with the general form (a layout, an address width, a "
    "table's home)",
    "order": "the same types, sums taken in another order or association",
    "precision": "a narrower type at a named place: judged by the final metric on real "
    "tasks",
}
#: the type of an operation or a stored name its record leaves out
GENERAL = "f64"
#: the operations a record's `operations` may name (a factor's fold: "linearize:<k>")
OPERATIONS = (
    "refresh",
    "linearize",
    "pivot",
    "schur",
    "backsub",
    "merit",
    "accept",
    "stop_eliminated",
    "stop_retained",
    "retract",
    "stop",
)
# Retraction and stopping read their own operation precision. The "accept" record
# is read by PointsSetup and handed through PlanStages to LaneCarrier; other
# producers do not currently consume that operation.
UNTYPED = ("retract", "stop")  # Dense Policy refuses their types, not PointsSetup.
#: the stored names an operation's `storage` may type, beside `V<i>` and `H<i>`
STORED_NAMES = ("Own", "P", "Inv", "E", "Scale", "S", "Raw", "Diag", "V", "G", "DX")
STORED_NAMES += ("Out", "Direct")
_INDEXED = re.compile(r"[VH]\d+")
_LEAVES = (type(None), str, int, float, np.number, np.bool_, FunctionType)


def refuse(name: str, asked, why: str, change: str = "") -> None:
    """Refuse the choice `name` (asked for as `asked`) by name."""
    change = change or "drop the hint, or prepare a problem it applies to"
    raise Refused([Refusal("setting", name, repr(asked), why, change)])


def stored_name(name: str) -> str:
    """`name`, refused when no kernel stores under it (`STORED_NAMES`, `V<i>`,
    `H<i>`)."""
    if name not in STORED_NAMES and not _INDEXED.fullmatch(name):
        why = f"no stored name of a generated kernel: one of {STORED_NAMES}, V<i>, H<i>"
        refuse("operations", name, why, "name a kernel's buffer parameter")
    return name


def operation_name(name: str) -> str:
    """`name`, refused when it is no operation (`OPERATIONS`, "linearize:<k>")."""
    base, _, k = name.partition(":")
    if base not in OPERATIONS or (k and (base != "linearize" or not k.isdigit())):
        why = f"no operation of a generated kernel: one of {OPERATIONS}"
        refuse("operations", name, why, 'name one, a factor\'s fold as "linearize:<k>"')
    return name


def serial(value):
    if callable(value):
        return value.__module__ + ":" + value.__qualname__
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    return value


@dataclass(frozen=True)
class Domain:
    """The values of a choice: `values` a flag's, a level's or a named form's, `str` any
    name, or None the positive integers and `also` (each value below one that the
    choice's words name: 0 "off", a negative row cap), but those a rule refuses: no
    integer choice admits a value it does not state. `rules`: ((fails, why, change),
    ...), each a failure of a kernel or a table that reads the choice. None is a value
    of a choice declared `| None` alone."""

    values: tuple | type | None = None
    rules: tuple = ()
    also: tuple = ()

    def __post_init__(self):
        if self.values is int:
            raise TypeError("an integer domain states its values: count(..., also=)")

    def admit(self, name, value, none=False):
        """`value` as a record stores it (a NumPy scalar's plain value, a flag's 0 or 1
        its bool, a level's bool its 0 or 1), refused by name when it is not a value of
        the choice `name`."""
        if value is None and none:
            return None
        plain = value.item() if isinstance(value, np.generic) else value
        if type(plain) is (self.values or int):
            if self.values is None and plain < 1 and plain not in self.also:
                low = "a positive integer" + f" or one of {self.also}" * bool(self.also)
                refuse(name, value, f"{plain} is not {low}", f"set {low}")
            for fails, why, change in self.rules:
                if fails(plain):
                    refuse(name, value, why.format(plain), change)
            return plain
        for v in self.values if type(self.values) is tuple else ():
            if type(plain) in (type(v), int, bool) and plain == v:
                return v
        what = {None: "an integer", str: "a string"}.get(self.values)
        what = (what or f"one of {self.values}") + (" or None" if none else "")
        refuse(name, value, f"expected {what}", f"set {what}")


def one_of(*values):
    return Domain(values)


def count(*rules, also=()):
    return Domain(None, rules, also)


def power_of_two(what, zero=False):
    kind = "a power of two" if zero else "a positive power of two"
    return (lambda v: v & (v - 1), "{} " + f"{what} is not {kind}", "")


FLAG = one_of(False, True)
#: a program's lanes are a `tl.arange`: at most Triton's TRITON_MAX_TENSOR_NUMEL
LANES = (lambda v: v > 1 << 20, "{} exceeds a Triton arange's 1048576 elements", "")
BLOCK = count(power_of_two("observations a program"), LANES)
#: 0 and None leave it to the launch: a warp per 32 lanes of its block
WARPS = (
    lambda v: v not in (0, 1, 2, 4, 8, 16, 32),
    "{} warps: CUDA takes a power-of-two num_warps of at most 1024 threads a block",
    "set 1, 2, 4, 8, 16 or 32",
)


class Hook(Domain):
    """A generator hook's values: None, a function, or a frozen record of immutable
    values (`_check_value`), refused by the name of the field that holds it."""

    def admit(self, name, value, none=False):
        _check_value(name, value)
        return value


HOOK = Hook()


def choice(general, decides, accuracy="bits", card=False, domain=None):
    """A field of a section. Its `domain` (`Domain`) is required but of a flag's."""
    if accuracy not in ACCURACY:
        raise ValueError(f"accuracy {accuracy!r}: one of {tuple(ACCURACY)}")
    if domain is None and type(general) is not bool:
        raise TypeError(f"the choice of general value {general!r} declares its domain")
    meta = dict(decides=decides, accuracy=accuracy, card=card, domain=domain or FLAG)
    return field(default=general, metadata=meta)


class _Section:
    """A section of a record: a field set to other than its general value is admitted
    by its domain where the section is made (`Domain.admit`), and stored as admitted."""

    def __init_subclass__(cls, name="", **kw):
        super().__init_subclass__(**kw)
        cls.section = name

    def __post_init__(self):
        admit_fields(self, self.section)


def admit_fields(record, name):
    """The one door of a record's fields (a section's, an operation's precision's): a
    field set to other than its general value is admitted by its domain and stored as
    admitted, or refused by its name. A record of records admits none again."""
    for key, general, domain, none, plain in domains(type(record)):
        value = getattr(record, key)
        if value is not general and type(value) is not plain:
            admitted = domain.admit(f"{name}.{key}", value, none)
            if admitted is not value:
                object.__setattr__(record, key, admitted)


def _as_is(domain):
    """The type a domain admits each value of as it is, if one (no rule or bound reads
    it)."""
    if domain is FLAG:
        return bool
    if type(domain) is not Domain or domain.rules or domain.values is None:
        return None
    return domain.values if type(domain.values) is type else None


def domains(cls) -> tuple:
    """A record's ((field, general value, domain, None admitted, the type its domain
    admits as it is), ...), made once."""
    if "_table" in cls.__dict__:
        return cls._table
    table = []
    for f in fields(cls):
        if f.metadata:
            domain = f.metadata["domain"]
        elif cls is Form:
            domain = FLAG if type(f.default) is bool else one_of(*FORM[f.name])
        elif f.type.startswith("Callable"):
            domain = HOOK  # (a hook of the generator's, not a choice)
        elif cls is OperationPrecision:
            domain = OPERATION[f.name]
        else:
            raise TypeError(f"{cls.__name__}.{f.name}: declare it with `choice`")
        none = "None" in f.type.split(" | ")
        table.append((f.name, f.default, domain, none, _as_is(domain)))
    cls._table = tuple(table)
    return cls._table


FORM = {
    "layout": ("aos", "soa", "pos", "class", "classpos", "classrow"),
    "solve": ("sqrt", "inverse"),
    "row": ("walk", "grid"),
    "own": ("proved", "atomic"),
    "index": ("i32", "i64"),
    "gradient": ("contract", "cross"),
    "pair_address": ("offset", "block"),
    "backsub": ("scalar", "block"),
}


@dataclass(frozen=True)
class Form(_Section, name="form"):
    """The eliminated block's stored form. `layout`: "aos" a lane's cross row together,
    (lane, position, component), "soa" (component, position, lane), "pos" (position,
    lane, component), "class" a padded row a lane at its class's width, "classpos"
    (class, position, lane) or "classrow" (class, lane, position) at the class's own
    width. `solve`: "sqrt" Z = L^-1 E in place and the products Z'Z, or "inverse" X =
    P^-1 E beside E and the products E'X. `row`: "walk" one program a block of lanes,
    looping over the positions of their cross rows, or "grid" one program a (block of
    lanes, position). `own`: "proved" a cross-row store whose (lane, position) the
    tables prove has one writer is plain, or "atomic". `index`: the tables' integers,
    "i32" (refused when an address passes 2^31) or "i64". `gradient`: the eliminated
    lanes' share of the reduced gradient is "contract" one more column of the
    contraction, or "cross" an atomic per position. `pair_address` (packed blocks): the
    contraction's items address a block by "offset", or by its "block" index within its
    width class. `backsub` (ragged packed blocks): "scalar" one walk over a row's
    positions, or "block" a packed block's product with the step stored by a kernel a
    width, then folded a row."""

    layout: str = "pos"
    solve: str = "sqrt"
    row: str = "walk"
    own: str = "proved"
    index: str = "i32"
    gradient: str = "contract"
    lower: bool = False
    packed: bool = False
    ragged: bool = False
    pair_address: str = "offset"
    backsub: str = "scalar"

    @property
    def table(self):
        return "*" + self.index

    def at(self, d, j, pos, lane, lanes="N"):
        if self.layout == "class":
            return (lane * d + j) * K.sym("W") + pos
        # (the lane's base `e_at` and its class's lanes `e_n` are the caller's)
        if self.layout == "classpos":
            return (K.sym("e_at") + pos * K.sym("e_n")) * d + j
        # (the lane's base `e_at`, in units of four positions, is the caller's)
        if self.layout == "classrow":
            return (K.sym("e_at") * 4 + pos) * d + j
        if self.layout == "aos":
            return (lane * K.sym("W") + pos) * d + j
        if self.layout == "pos":
            return (pos * K.sym(lanes) + lane) * d + j
        return (j * K.sym("W") + pos) * K.sym(lanes) + lane

    @property
    def right(self):
        return "E" if self.solve == "sqrt" else "X"


STORED = Form("soa", "inverse", "grid", "atomic", "i64")
CLASS = Form("class", "inverse", "grid", "atomic", "i64")


def _pairs(name, value, kind):
    """`value`, a tuple of (str, `kind`) pairs, else refused by `name`."""
    if type(value) is tuple:
        for pair in value:
            if type(pair) is not tuple or len(pair) != 2:
                break
            if type(pair[0]) is not str or type(pair[1]) is not kind:
                break
        else:
            return value
    refuse(name, value, f"expected a tuple of (str, {kind.__name__}) pairs")


_ONCE = {}  # {(id, check): a tuple it admitted}, held: its id is not reused


def _once(value, check):
    """`value`, admitted by `check` once a tuple: a tuple of immutable values that is
    admitted stays so (a record's `having` hands its tuples on)."""
    if _ONCE.get((id(value), check)) is not value:
        check(value)
        if len(_ONCE) > 4096:
            _ONCE.clear()
        _ONCE[id(value), check] = value
    return value


def _storage(value):
    for name, kind in _pairs("operations.storage", value, str):
        if stored_name(name) and kind not in TYPES:
            refuse("operations.storage", value, f"{name}: expected one of {TYPES}")


def _dot(value):
    pair = type(value) is tuple and tuple(map(type, value)) == (str, str)
    if not pair or value[0] not in DOTS or value[1] not in TYPES:
        refuse("operations.dot", value, f"expected (one of {DOTS}, one of {TYPES})")


def _operations(value):
    for name, _ in _pairs("operations", value, OperationPrecision):
        operation_name(name)


class Checked(Domain):
    """A tuple's domain, a check of the whole (`values`), run once a tuple."""

    def admit(self, name, value, none=False):
        return _once(value, self.values)


#: the types a kernel works and stores in (the expressions' casts), a dot's input
#: precision ("scalar" no dot unit; the verifier refuses single-pass "tf32")
TYPES, DOTS = ("f32", "f64"), ("ieee", "tf32x3", "scalar")
#: the fields of an operation's precision (`OperationPrecision`) but its hooks: its
#: sums "class" class-local or "global"
OPERATION = dict(storage=Checked(_storage), dot=Checked(_dot), fusion=FLAG)
OPERATION |= dict.fromkeys(("arithmetic", "partial", "shared"), one_of(*TYPES))
OPERATION |= dict(expression=one_of(*TYPES), scope=one_of("global", "class"))


def _check_value(name, value):
    if type(value) in (tuple, frozenset):
        for item in value:
            _check_value(name, item)
    elif is_dataclass(type(value)) and type(value).__dataclass_params__.frozen:
        for f in fields(value):
            _check_value(f"{name}.{f.name}", getattr(value, f.name))
    elif not isinstance(value, _LEAVES):
        refuse(name, value, "expected an immutable value")


@dataclass(frozen=True)
class OperationPrecision:
    """One operation's reads, work, dot, program sum and shared destinations."""

    storage: tuple[tuple[str, str], ...] = ()
    arithmetic: str = "f64"
    dot: tuple[str, str] = ("ieee", "f64")
    partial: str = "f64"
    shared: str = "f64"
    scope: str = "global"
    expression: str | None = None
    storage_rule: Callable | None = field(default=None, compare=False, repr=False)
    boundaries: Callable | None = field(default=None, compare=False, repr=False)
    fusion: bool | None = None

    def __post_init__(self):
        admit_fields(self, "operations")

    def dtype(self, port):
        """The type `port` is stored in (`GENERAL` when the record leaves it out)."""
        types = dict(self.storage)
        return types[port] if stored_name(port) in types else GENERAL

    def expressions(self, roots):
        """Evaluate complete scalar expressions in this operation's arithmetic.

        The general program preserves its declared cuts. A narrowed program rounds
        floating inputs and explicit casts before subsequent arithmetic.
        """
        if self.arithmetic == GENERAL:
            return roots

        def typed(node, made):
            if node.op == "cast":
                return ex.cast(made[id(node.args[0])], self.arithmetic)
            if node.op == "in" and node.kind == "f":
                return ex.cast(node, self.arithmetic)
            return None

        return ex.rebuild(roots, typed)

    @property
    def class_local(self) -> bool:
        """Whether its sums are class-local (`class_sums`: a square a class, merged in
        fp64). Scalar folds can also merge class-local fp64 sums."""
        return self.shared == "f32" or (
            self.scope == "class" and self.dot[0] == "scalar"
        )


@dataclass(frozen=True)
class Fold(_Section, name="fold"):
    """The observation fold: Linearize with the elimination's sums, one kernel a
    factor."""

    owner: str = choice(
        "observation",
        'who owns a program: a block of observations, or ("eliminated") a '
        "block of eliminated rows whose members it folds in registers",
        "order",
        domain=one_of("observation", "eliminated"),
    )
    pair_last: bool = choice(
        False,
        "join the last constant-weight factor to an earlier observation fold",
        "order",
    )
    class_reads: bool = choice(
        False,
        "an owner's gathers are proved per class at prepare (class constant, "
        "owner, member, member-major), not read through per-observation "
        "tables",
        "bits",
    )
    plain_stores: bool = choice(
        False,
        "the folds are the only writers of their pivot and cross rows: plain "
        "stores, a later factor's at a shared column an addition",
        "bits",
    )
    class_fixed: bool = choice(
        False,
        "the fixed flags' rows are proved per class like the gathers: no "
        "per-observation index table",
        "bits",
    )
    pack_tile: bool = choice(
        False,
        "a column folded into another one (a reduced row an observation "
        "reads twice) leaves the fold's tile: the tile is as wide as the "
        "columns it keeps",
        "bits",
    )
    shared_tile: bool = choice(
        False,
        "an owner's fold sums its members' Gram tile once, in one register "
        "tile the reduced block, the gradient and the diagonal read at the "
        "tail (not one masked tile each)",
        "bits",
    )
    live_tile: bool = choice(
        False,
        "the shared Gram tile is summed on the lanes its tail readers take alone: the "
        "same additions in the same member order there, no other lane live",
        "bits",
        card=True,
    )
    split_tile: bool = choice(
        False,
        "the shared Gram tile in two halves of 16 columns, the owner's stable columns "
        "and the others: a member adds the products of the others, the stable "
        "columns' own product is summed for the tail, when each half fits",
        "order",
        card=True,
    )
    residual_dot: bool = choice(
        False,
        "when the kept columns fill a power-of-two tile of at least 16 columns, the "
        "residual folds in a dot of its own: the Gram and the gradient keep the "
        "weighted fp32 columns and their lane order, the tile no column wider",
        "order",
        card=True,
    )
    cross_first: bool = choice(
        False,
        "the pivot and cross products before the Gram: their unweighted columns "
        "need not live across its dot and scatter (a joined tile by a hint alone)",
        "order",
        card=True,
    )
    uniform_reads: bool = choice(
        False,
        "a gathered field of one row (a shared camera row) is read once a "
        "lane before the member loop, not once a member: what it and the "
        "owner alone decide (the source ray, its divisions) leaves the loop",
        "order",
    )
    affine_places: bool = choice(
        False,
        "a block's cross places from its first one: one load a block and member",
        "bits",
    )
    address32: int = choice(
        0,
        "address arithmetic in 32 bits: 1 the class, place and row-base "
        "scalars, 2 the class's column vectors too",
        "bits",
        domain=one_of(0, 1, 2),
    )
    hoists: bool = choice(
        False,
        "a read that depends on a coarser key than the observation is stored "
        "once (the plan's hoists): evaluated in fp64 at the refresh, where "
        "the fold evaluates it in its own arithmetic",
        "precision",
    )
    edge_classes: bool = choice(
        False,
        "the fold's classes come from the view-graph edge signatures, not "
        "from per-observation column rows",
        "bits",
    )
    keep_cost: bool = choice(
        False, "keep the fold's cost write when only its products are read", card=True
    )
    block_costs: bool = choice(
        False, "the cost partial is one a program, not one an observation", "order"
    )
    live_reads: bool = choice(
        False, "only the inputs the lowered kernel reads are bound", "bits"
    )
    rows: int | None = choice(
        None,
        "most rows a program of a class kernel (the Schur pipeline's own cap aside)",
        "order",
        card=True,
        domain=count(also=(0,)),
    )
    column_tile: int = choice(
        0,
        "the fold's class columns in tiles of this width, 0 the whole padded row",
        "order",
        domain=count(also=(0,)),
    )
    maxnreg: int | None = choice(
        None,
        "the fold kernel's register cap (occupancy against spills)",
        "bits",
        card=True,
        domain=count(),
    )
    tile_maxnreg: int | None = choice(
        None,
        "the register cap of the fold in column tiles (fold.column_tile)",
        "bits",
        card=True,
        domain=count(),
    )
    block: int = choice(
        128, "observations a program of the stored forms", "order", domain=BLOCK
    )
    observation_block: int | None = choice(
        None,
        "observations a program of the stored fold alone, None `block`",
        "order",
        card=True,
        domain=BLOCK,
    )
    gradient_apart: bool = choice(
        False, "the direct gradient in its own kernel", "order"
    )
    direct_layout: str = choice(
        "aos",
        'the direct blocks\' rows: "aos" or "soa"',
        "bits",
        domain=one_of("aos", "soa"),
    )
    inputs32: bool = choice(
        False,
        "the fold and merit kernels gather their input tables in fp32, a "
        "moving table converted once a launch",
        "bits",
    )
    index32: bool = choice(
        False,
        "their per-observation gather tables are stored int32, one copy a path",
        "bits",
    )
    lower_reads: Callable | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Schur(_Section, name="schur"):
    """The Schur pipeline: Products and Assemble. With `ranges` it is the owner walk."""

    products: str = choice(
        "sets",
        'how the products are formed: "sets" or "rows" stored and '
        'contracted, "destination" contracted into the reduced blocks, '
        '"class" class rows reduced by a class kernel',
        "order",
        domain=one_of("sets", "rows", "destination", "class"),
    )
    keep_point_flags: bool = choice(
        False,
        "retain each pivot flag for inspection beside the composed window verdict",
    )
    compose: bool | str = choice(
        False,
        "form the observation, point prior, pivot and class products in one owner walk "
        "(True for Triton or 'gluon' for explicit placement)",
        "order",
        domain=one_of(False, True, "gluon"),
    )
    vector_reassociate: bool = choice(
        True, "range-final vector sums may reassociate within their FP32 bound", "order"
    )
    prior_reassociate: bool = choice(
        True, "range-final prior sums may reassociate in accumulator precision", "order"
    )
    cost_reassociate: bool = choice(
        True, "range-final costs may reassociate within their FP64 sum bound", "order"
    )
    tile_prefetch: bool = choice(
        False,
        "the class's tile and dependent value prefetch each measure faster on this "
        "device; offer both, still checking compiled resources",
    )
    checked_rounding: bool = choice(
        False,
        "offer integer TF32 rounding alone for a Gluon class measured faster with it; "
        "the support vote still proves its operands and compiled residency admits it",
    )
    placed_warps: int = choice(
        4,
        "warps a program of a placed bucket of the Gluon owner walk, a warp per 32 "
        "point lanes: a card row of the bucket's view count (`views`) sets its own",
        "order",
        card=True,
        domain=one_of(1, 2, 4, 8, 16),
    )
    placed_maxnreg: int = choice(
        128,
        "the register cap of a placed bucket's program, as `placed_warps`",
        "bits",
        card=True,
        domain=count(
            (lambda v: v > 255, "{} registers: a thread holds 255", "set at most 255")
        ),
    )
    recover: bool = choice(
        False,
        "the Gluon owner walk forms each view's direct Gram over its basis columns and "
        "recovers a certified relation's columns at the range's end (`plan.relation`): "
        "a hint that the direct rows stay finite, which no late ordinary replay checks",
    )
    recover_tolerance: int = choice(
        4096,
        "the cancellation `recover` accepts: a view whose recovered diagonal d has "
        "(sum_k |A_ki| sqrt(G_kk))^2 over this times d refuses its step "
        "(`cancellation`: the fp32 basis Gram's rounding over the ordinary bound). "
        "With recover_guard on, the same view's guard accepts cross-row FP32 rounding "
        "at sqrt(tolerance) "
        "on the reduced system's scale (64x at 4096); per-edge amplification over "
        "ordinary products can grow as |t_rel| / |p_host|, which the absolute term of "
        "the componentwise reference bound includes. With the guard off this is "
        "unchecked",
        "bits",
        domain=count(power_of_two("an accepted amplification")),
    )
    recover_guard: bool = choice(
        False,
        "`recover`'s runtime guard: a view whose recovered diagonal cancelled past "
        "`recover_tolerance`, or off its relation's premise, refuses its step by name; "
        "off, the recovered entries are published as formed (on the measured "
        "real cases it fires on none at the tolerance, their final cost unchanged)",
        "precision",
    )
    recover_fp32: int = choice(
        0,
        "`recover`'s passes in fp32, from the last: 1 its second (A^T N from the "
        "first's fp32 tile), 2 both",
        "precision",
        domain=one_of(0, 1, 2),
    )
    recover_cross: bool | str = choice(
        "auto",
        "form cross rows from the recovered Gram's certified basis, per member in "
        "FP32 before summing views; auto uses every active Gram recovery with disjoint "
        "cross destinations, True declares that the saved derivative work pays, "
        "False disables it",
        "order",
        domain=one_of(False, True, "auto"),
    )
    point_products: bool = choice(
        False,
        "one owner forms the scalar pivot and its normalized class products",
        "order",
    )
    ranges: int = choice(
        0,
        "the owner walk: an owner's rows in this many ranges of whole steps, "
        "one program a (range, tile pair). 0 the tile grid",
        "order",
        card=True,
        domain=count(also=(0,)),
    )
    rows: int | None = choice(
        None,
        "rows a step of the class Schur",
        "order",
        card=True,
        domain=count(also=(0,)),
    )
    tile: int = choice(
        0,
        "the output tile of the normalized class Schur, 0 the whole padded row",
        "order",
        card=True,
        domain=count(also=(0,)),
    )
    column_tile: int = choice(
        0,
        "the class Schur's columns in tiles of this width (merge1's column "
        "tiling), 0 off",
        "order",
        domain=count(also=(0,)),
    )
    warps: int | None = choice(
        None,
        "warps a program of the class Schur, None the launch section's",
        "order",
        card=True,
        domain=count(WARPS, also=(0,)),
    )
    stages: int | None = choice(
        None,
        "the walk loop's pipeline stages, None the backend's",
        "bits",
        card=True,
        domain=count(),
    )
    maxnreg: int | None = choice(
        None,
        "the class Schur's register cap",
        "bits",
        card=True,
        domain=count(),
    )
    row_pad: int = choice(
        4,
        "class-major rows: a position's lanes padded to this multiple (the "
        "walk's step drops the lane mask)",
        "bits",
        card=True,
        domain=count(),
    )
    rows_outer: bool = choice(
        False, "the walk's row range is the slowest grid axis", "order"
    )
    lean: bool = choice(
        False,
        "the walk scales one tile by the inverse pivot and folds the "
        "gradient on diagonal pairs only",
        "order",
    )
    scaled_rows: bool = choice(
        False,
        "with lean: the inverse pivot is stored in the walk's row order "
        "before the launch",
        "order",
    )
    vector_mask: bool = choice(
        False,
        "the walk's row mask in units of four lanes, so a tile loads in "
        "16-byte vectors",
        "bits",
    )
    fold_once: bool = choice(
        False,
        "the walk's gradient fold reduces across the warp once a program, "
        "after its steps",
        "order",
    )
    live: bool = choice(
        False,
        "the walk's grid lists only its live (row range, tile pair) programs",
        "bits",
    )
    address32: bool = choice(
        False, "the walk's table entries and addresses in 32 bits", "bits"
    )
    normalize: bool = choice(
        False,
        "scalar pivots: the rows are scaled by the inverse root pivot, no "
        "stored inverse",
        "order",
    )
    upstream: bool = choice(
        False, "the normalization is applied where the rows are written", "order"
    )
    vector_width: int = choice(
        0,
        "reduced fields at most this wide are vector positions of the class Schur",
        "order",
        domain=count(also=(0,)),
    )
    compact_columns: bool = choice(
        False, "a class keeps only the columns it holds", "bits"
    )
    chunk: int = choice(
        32, "items a chunk of the stored contraction", "order", domain=count()
    )
    pair_order: str = choice(
        "count",
        "the stored contraction's destination blocks in the order of their "
        'item count ("count", the longest first) or of their reduced column '
        '("column")',
        "order",
        domain=one_of("count", "column"),
    )


@dataclass(frozen=True)
class Backsub(_Section, name="backsub"):
    """The back-substitution."""

    owner: bool = choice(
        False, "one program a block of owners, the member walk of the fold", "order"
    )
    contract: bool = choice(
        False,
        "the owner walk contracts the members' Jacobians with the step, no "
        "stored cross row",
        "order",
    )
    tangent: bool = choice(
        False,
        "the owner walk's J dx is one directional derivative of the residual "
        "along the step (one tangent sweep seeded with the step), not a "
        "product a Jacobian column",
        "order",
    )
    step32: bool = choice(
        False,
        "the owner walk reads the solved step in fp32, converted once an outer",
        "precision",
    )
    rebase: bool = choice(
        False,
        "the block step reads a block through one 64-bit row address, its "
        "elements at constant offsets",
        "bits",
    )
    fold_constant: bool = choice(
        False,
        "the block step's fold has the layout's block width as a compile-time constant",
        "bits",
    )
    step_columns: bool = choice(
        False,
        "the block step's first columns are stored contiguous, as it reads them",
        "bits",
    )


@dataclass(frozen=True)
class Merit(_Section, name="merit"):
    """The merit evaluation."""

    owner: bool = choice(
        False, "one program a block of owners, the member walk of the fold", "order"
    )


@dataclass(frozen=True)
class Solve(_Section, name="solve"):
    """The reduced system the Schur pipeline writes and the solve reads."""

    destination: str = choice(
        "dense",
        "the reduced matrix's stored form",
        "bits",
        domain=one_of("dense", "block_csr"),
    )


MEMBER_PRECISION = (
    "fp32 rounds pixel coordinates above 2^24, steps below about 1e-4 px at 1024, "
    "and weights outside fp32's range. A class registered with "
    "storage.member_fp64=True keeps fp64."
)


@dataclass(frozen=True)
class Storage(_Section, name="storage"):
    """What is held, in which form and for how long."""

    member_major: bool = choice(
        False,
        "an immutable member input is repacked (member, owner) once at "
        "prepare: a warp's lanes read contiguous bytes",
        "bits",
    )
    member_fp64: bool = choice(False, MEMBER_PRECISION, "precision")
    release_source: bool = choice(
        False,
        "with member_major: the owner-major original gets no buffer, the card holds "
        "its member-major copy, and its snapshot too for a datum given on a device "
        'whose every reader keeps it there (`snapshot` "device")',
        "bits",
    )
    snapshot: str = choice(
        "host",
        "where the plan keeps an input's snapshot, the rows each solve "
        'restores, of a datum given on a device: "host" (moved there once at '
        'prepare, no copy left on the card) or "device" (its clone, no transfer)',
        "bits",
        domain=one_of("host", "device"),
    )
    typed: bool = choice(
        False, "a buffer is allocated in the type its operations store", "bits"
    )
    compact_inputs: bool = choice(
        False,
        "an input read only in fp32 is uploaded in fp32",
        "precision",
    )
    shared_lifetimes: bool = choice(
        False,
        "buffers whose lifetimes do not overlap share storage: the fold's "
        "and the walk's class sums, the stages' scratch",
        "bits",
    )


@dataclass(frozen=True)
class Tables(_Section, name="tables"):
    """The index tables built at prepare."""

    narrow: bool = choice(
        False, "an int64 table whose values fit is stored int32", "bits"
    )
    shared: bool = choice(
        False, "a table equal in content to one already built is held once", "bits"
    )
    host: bool = choice(
        False,
        "the per-observation lane and row tables stay on the host: the owner "
        "tables replace them before the first launch",
        "bits",
    )
    preserve_keys: bool = choice(
        False,
        "the class tables keep the caller's key order (the classes, so their "
        "sums, in another order)",
        "order",
    )


def _not_target(v: str) -> bool:  # (`launch.target`: a GPU target's name)
    return v[:3] != "sm_" or not v[3:].isdigit()


@dataclass(frozen=True)
class Launch(_Section, name="launch"):
    """Compile and launch options of every kernel. Which plan nodes the generator
    implements is the cover's decision, not a choice."""

    shape: str = choice(
        "",
        "the shape class whose measured card numbers fill the unset card "
        'choices, "" none',
        "order",
        domain=Domain(str),
    )
    warps: int | None = choice(
        4,
        "warps a program, None the backend's choice",
        "order",
        card=True,
        domain=count(WARPS, also=(0,)),
    )
    retract_block: int | None = choice(
        None,
        "rows a program of a field's generated retraction, None 128",
        "bits",
        card=True,
        domain=count(power_of_two("rows a program"), LANES),
    )
    fp_fusion: bool = choice(
        False, "the backend may contract a multiply and an add", "order"
    )
    device_scalars: bool = choice(
        False,
        "the outer loop's scalars stay device tensors (a captured iteration)",
        "bits",
    )
    target: str | None = choice(
        None,
        "the GPU target the kernels are lowered for, None the device's default "
        "(`Backend.lowering`: the binary is the device's). A named one is an explicit "
        "record as any other and compiles the same kernels where it names the default",
        "order",
        domain=Domain(str, ((_not_target, "{}: not sm_<major><minor>", "name one"),)),
    )


SECTIONS = dict(
    fold=Fold,
    schur=Schur,
    backsub=Backsub,
    merit=Merit,
    solve=Solve,
    storage=Storage,
    tables=Tables,
    launch=Launch,
)


@dataclass(frozen=True)
class Record:
    """A specialization record. `asks`: the choice that selects it and the values that
    do, () any value but the general one. `choices`: the choices that exist only in a
    plan that has the record."""

    kind: str
    what: str
    asks: tuple
    choices: tuple


RECORDS = {
    "stored": Record(
        "eliminator",
        "the stored products: a factor's blocks stored, then contracted",
        ("schur.products", ("sets", "rows", "destination")),
        (
            "fold.observation_block",
            "schur.chunk",
            "schur.pair_order",
        ),
    ),
    "classes": Record(
        "eliminator",
        "class rows: an eliminated row's cross row padded to its class, "
        "reduced by a class kernel",
        ("schur.products", ("class",)),
        (
            "fold.owner",
            "fold.rows",
            "fold.column_tile",
            "fold.affine_places",
            "fold.address32",
            "fold.edge_classes",
            "schur.ranges",
            "schur.rows",
            "schur.tile",
            "schur.column_tile",
            "schur.warps",
            "schur.stages",
            "schur.maxnreg",
            "schur.normalize",
            "schur.point_products",
            "schur.compose",
            "schur.tile_prefetch",
            "schur.placed_warps",
            "schur.placed_maxnreg",
            "schur.recover",
            "schur.recover_tolerance",
            "schur.recover_guard",
            "schur.recover_fp32",
            "schur.recover_cross",
            "schur.upstream",
            "schur.vector_width",
            "schur.compact_columns",
            "tables.preserve_keys",
        ),
    ),
    "owner": Record(
        "eliminator",
        "the owner fold of a scalar pivot: one program a block of eliminated "
        "rows, its members folded in registers",
        ("fold.owner", ("eliminated",)),
        (
            "fold.class_reads",
            "fold.pair_last",
            "fold.plain_stores",
            "fold.class_fixed",
            "fold.pack_tile",
            "fold.shared_tile",
            "fold.live_tile",
            "fold.split_tile",
            "fold.residual_dot",
            "fold.cross_first",
            "fold.uniform_reads",
            "backsub.owner",
            "backsub.contract",
            "backsub.tangent",
            "backsub.step32",
            "merit.owner",
            "storage.member_major",
            "storage.release_source",
            "storage.member_fp64",
            "tables.host",
        ),
    ),
    "walk": Record(
        "eliminator",
        "the owner walk of the class Schur: one program a (row range, output "
        "tile pair)",
        ("schur.ranges", ()),
        (
            "schur.rows_outer",
            "schur.lean",
            "schur.scaled_rows",
            "schur.vector_mask",
            "schur.fold_once",
            "schur.live",
            "schur.address32",
        ),
    ),
    "class_major": Record(
        "layout",
        "class-major cross rows at the class's own width",
        ("form.layout", ("classpos", "classrow")),
        ("schur.row_pad",),
    ),
    "block_step": Record(
        "eliminator",
        "the block step of the back-substitution: a packed block's product "
        "with the step stored, then folded a row",
        ("form.backsub", ("block",)),
        ("backsub.rebase", "backsub.fold_constant", "backsub.step_columns"),
    ),
}
OWNER = {
    name: record for record, r in RECORDS.items() for name in r.choices
}  # (a choice in no record is common policy)


@dataclass(frozen=True)
class Choices:
    fold: Fold = Fold()
    schur: Schur = Schur()
    backsub: Backsub = Backsub()
    merit: Merit = Merit()
    solve: Solve = Solve()
    storage: Storage = Storage()
    tables: Tables = Tables()
    launch: Launch = Launch()
    form: Form = STORED
    operations: tuple[tuple[str, OperationPrecision], ...] = ()
    hints: frozenset = field(default=frozenset(), compare=False)

    def __post_init__(self):
        for name, cls in _SECTION.items():
            section = getattr(self, name)
            if type(section) is not cls:  # (a section admitted itself, when made)
                refuse(name, section, f"expected a {cls.__name__} record")
        if type(self.hints) is not frozenset or set(map(type, self.hints)) - {str}:
            refuse("hints", self.hints, "expected a frozenset of names")
        _once(self.operations, _operations)

    def record(self):
        return serial(asdict(self))

    def operation(self, name):
        """The types of the operation `name`: its own record, else its base's (a
        factor's fold without one: "linearize"), else the general form's."""
        ops = dict(self.operations)
        for known in (operation_name(name), name.partition(":")[0]):
            if known in ops:
                return ops[known]
        return OperationPrecision()

    def typed(self, roles, templates=None):
        """The record with the fold of each factor k typed as `templates`[`roles`[k]],
        the role templates its class declares (0 one residual a match, 1 one a pivot
        row or one that keeps no column: its measured linearize:0 and :1). The
        record's own entry for k wins where it is not the template its number was
        measured as. A class that declares none names its factors' by their number."""
        if templates is None:
            return self
        ops, typed = dict(self.operations), {}
        for k, role in roles.items():
            own = ops.get(f"linearize:{k}")
            measured = templates[k] if k < len(templates) else None
            mine = own in (None, measured)  # (the record's own: kept)
            typed[f"linearize:{k}"] = templates[role] if mine else own
        return replace(self, operations=tuple((ops | typed).items()))

    def get(self, name):
        section, key = _split(name)
        return getattr(getattr(self, section), key)

    def having(self, values, hint=False):
        """A copy with `section.field` names set. `hint`: the caller's own choices,
        refused when they do not apply."""
        out = {}
        for name, value in values.items():
            section, key = _split(name)
            out.setdefault(section, {})[key] = value
        out = {s: replace(getattr(self, s), **kw) for s, kw in out.items()}
        return replace(
            self, **out, hints=self.hints | set(values) if hint else self.hints
        )

    def general(self, name):
        section, key = _split(name)
        return next(f.default for f in fields(_SECTION[section]) if f.name == key)

    def selects(self, record):
        """Whether these choices ask for a specialization record."""
        name, values = RECORDS[record].asks
        return (
            self.get(name) in values if values else self.get(name) != self.general(name)
        )

    def records(self):
        """The choices by record: the common policy, then each specialization record or
        None when they do not ask for it."""
        out = {
            "policy": {
                name: self.get(name) for name, *_ in declared() if name not in OWNER
            }
        }
        return out | {
            record: {name: self.get(name) for name in r.choices}
            if self.selects(record)
            else None
            for record, r in RECORDS.items()
        }

    # Views over `operations`: the types an operation stores and works in.
    observation_dot = property(lambda self: self.operation("linearize").dot)
    schur_dot = property(lambda self: self.operation("schur").dot)
    pivot_dtype = property(lambda self: self.operation("pivot").arithmetic)
    backsub_dtype = property(lambda self: self.operation("backsub").arithmetic)
    direct_dtype = property(lambda self: self.operation("linearize").storage_rule)
    precision_boundaries = property(lambda self: self.operation("linearize").boundaries)
    observation_dtype = property(
        lambda self: (
            self.operation("linearize").expression
            or self.operation("linearize").arithmetic
        )
    )
    partial_dtype = property(lambda self: self.operation("linearize").dtype("E"))

    @property
    def rounds_data(self) -> bool:
        """Whether its kernels round a factor's data to fp32
        (`applicable.data_rounded`): its observation, a fold or the merit computes in
        fp32 or stores a gathered input in fp32, or its fold tables or member copies
        are fp32."""
        ops = [
            op
            for name, op in self.operations
            if name.partition(":")[0] in ("linearize", "merit")
        ]
        return (
            self.observation_dtype != "f64"
            or any((op.expression or op.arithmetic) != "f64" for op in ops)
            or any(
                t == "f32"
                for op in ops
                for p, t in op.storage
                if p[:1] == "V" and p[1:].isdigit()
            )
            or self.fold.inputs32
            or (self.storage.member_major and not self.storage.member_fp64)
        )


#: every record a choice's name may start with: the sections and the stored form
_SECTION = SECTIONS | {"form": Form}

# The qualified scalar, all-held program keeps storage in fp64. Each operation's
# record is part of the implementation and kernel keys, including the lane decision.
POINTS_F32 = Choices(
    operations=tuple(
        (name, OperationPrecision(arithmetic="f32", partial="f32"))
        for name in (
            "linearize",
            "merit",
            "pivot",
            "backsub",
            "retract",
            "stop",
            "refresh",
            "accept",
        )
    )
)


def _chart_operations(chart):
    return tuple(
        (name, value)
        for name, value in zip(types.READS, content(chart))
        if name in ("perturb", "retract", "stopping_increment")
    )


POINTS_DEFAULTS = (("landmark", _chart_operations(LogInvDepth()), POINTS_F32),)


def points_choices(scope, charts, requested=None, stated=True):
    """Resolve scalar arithmetic from declared scope and chart operations, or an
    explicit record. The rule and resolved record are keyed, independent of names.
    A factor that does not state `fp32_data` (`stated` False) keeps the fp64 record.
    """
    if requested is not None:
        return requested
    for on, operations, choice in POINTS_DEFAULTS:
        if (
            stated
            and scope == on
            and charts
            and all(_chart_operations(chart) == operations for chart in charts)
        ):
            return choice
    return Choices()


def _split(name: str) -> tuple:
    """(section, field) of the choice `name`, refused by name when there is none."""
    section, _, key = name.partition(".")
    known = section in _SECTION and key in {f.name for f in fields(_SECTION[section])}
    if not known:
        refuse(name, name, "no such choice", "name a declared choice (`declared`)")
    return section, key


def declared():
    """Every choice: (name, general value, decides, accuracy, card)."""
    return [
        (
            f"{s}.{f.name}",
            f.default,
            *(f.metadata[k] for k in ("decides", "accuracy", "card")),
        )
        for s, cls in SECTIONS.items()
        for f in fields(cls)
        if f.metadata
    ]


__all__ = [
    "ACCURACY",
    "GENERAL",
    "OPERATIONS",
    "POINTS_F32",
    "RECORDS",
    "SECTIONS",
    "CLASS",
    "STORED",
    "STORED_NAMES",
    "UNTYPED",
    "Choices",
    "Form",
    "OperationPrecision",
    "Record",
    "choice",
    "declared",
    "operation_name",
    "refuse",
    "stored_name",
]
