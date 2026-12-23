# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The plan's typed records: what a buffer holds (its port), what a node computes (its
kind and its buffers) and when (its region's rate). A node says what is computed, never
how: a choice of how is a schedule's.

Ports (what a buffer holds):
    Values(field)          an unknown field's rows (its storage per row)
    DataRows(field)        a data field's rows, or a count's (one number per row)
    Mask(field)            a retained field's held components per row
    Rows(factor, cols)     per observation of `factor`, blocks over its retained
                           columns `cols`: ((trace input, its free components), ...)
    Pivots(field)          per row of an eliminated field
    Blocks(batch, rank)    over the block sets of an elimination (`extent.Batch`): a
                           set's blocks (rank 1) or their square (rank 2)
    Reduced(rank, columns) over the reduced unknowns: `columns` ((field, its free
                           components), ...) in order, a row's components together
    Scalar(name)           one number of the solve's loop
    Hoisted(factor, space, nodes)   per row of `space`, a side of `factor`'s join,
                           the step-free `nodes` of its trace (`hoist.cuts`)
    Resource(kind)         what an implementation keeps between two nodes (a factor)

Nodes (what is computed; each field a buffer, a tuple of buffers or a fact):
    Refresh     a factor's stored rows `out` (as an observation gathers them) at the
                gathered values: at the rate of what they read
    Linearize   the factors' residuals, losses and Jacobians at the gathered values:
                per factor its `direct` blocks [J'WJ | J'Wr] over its retained columns
                and, eliminating `eliminate`, its `rows` blocks Jl'WJ; per eliminated
                row `pivots` [the damped Jl'WJl | Jl'Wr | its damping], damped by
                `damping` on the phase's first diagonal (`scale`); the `cost`, its
                observations whose every block is held (`fixed`) left out, its
                stored rows gathered, not computed (`stored`)
                (`form`: how the keyed kernels compute it, `keyed.Form`; None:
                they do not)
    Products    the eliminated rows' Schur products per block set: `out` (blocks,
                vector)
    Assemble    the reduced `system` and `gradient` (the direct blocks less the
                products), the direct blocks' `diagonal` and gradient (`raw`)
    Stop        the stopping gradient `out` at the linearization point: the largest
                stopping increment of the moved fields' committed `values`, a
                retained one's by the `raw` gradient at its free components
                (`masks`), an eliminated one's by its `pivots`' gradient column.
                `closing`: the same under the masks of the phase run before
                (`before`, placed at the phase's entry), which at a phase's first
                linearization is that phase's closing gradient; None where there is
                no such phase, or it moved a component this one gives no column
    Damp        `out` (the damped symmetric system, the damping added)
    Factorize   the damped system's factor over the free columns (`mask`)
    Solve       the `step` over the free columns, its share of the model `decrease`
    Backsub     the eliminated rows' step `out`, its share of the decrease
    Retract     a field's candidate rows `out` (retracted by `step`, on its box), its
                shares of the norms (`norms`: the values', the step's)
    Evaluate    the `merit` at the gathered values, its stored rows gathered
                (`stored`: a set whose reads moved is refreshed at the candidate)
    Sample      a line search's trial point (a region's `search`): each moved
                field's `trial` rows, its committed `values` after `alpha` times
                its step, on its box (`steps` and `masks`: its Retract's `step`
                and `mask`; `stages`: those of them a row-form stage's, whose
                step is their rows' own). `sampled`: the merit
                at the gathered trial rows, its derivative along the steps there,
                the trial step's squared norm, the steps' largest entry

A row-form stage (`Stage`: a field each row of which one observation owns,
`ir.analysis.elimination`, over the components `free` its phase frees) is eliminated
inside each observation's rows, before anything is contracted. A region holds the
stages of its phase alone: a field the phase holds whole has none. A node names the
stages it computes in `stages`. Each buffer of a stage is a field of its own:
    Linearize   `stages`, innermost first. Per stage: its held components
                (`stage_masks`, read), the phase's first diagonal of its rows
                (`references`, added into), its gradient over its rows
                (`gradients`, zero at a component the phase holds) and per factor
                its record (`records`, None where the factor does not read it): per
                local scalar [its inverse | its gradient | its damping | its cross
                row over the columns that remain]. The inverse is 0 where the
                scalar is held and -1 where a free one failed. `direct`, `rows` and
                `pivots` are then the reduced ones. `raws`: per factor its
                `direct` block as its unreduced rows give it (None: it reads no
                stage, or has no such column). `raw`: the pivot rows' unreduced
                [diagonal | gradient], of the pivot blocks the unreduced rows
                sum to, which the pivot's damping and first diagonal read
    Assemble    `raws`: (a direct buffer, its unreduced one) pairs. The `diagonal`
                and the `raw` gradient are those of the unreduced blocks, summed
                as the system's are (rows two inputs share coalesce)
    Stop        `values` and `masks` hold the stages' after the retained fields'.
                A stage's gradient is its `gradients` entry, a pivot's the
                gradient column of its `raws` entry (None: its `pivots`' own)
    Backsub     of a stage (`stages`: that one, then those eliminated after it):
                `rows` its records, `step` the reduced step, `steps` the pivot's
                step, then those later stages'. `out` is its field's step. A
                failed scalar clears `solved`
    Retract     of a stage (`stages`: that one): `step` is its field's rows' own,
                `mask` its held components
"""

from __future__ import annotations

import math
from dataclasses import dataclass, make_dataclass
from enum import Enum
from types import MappingProxyType
from typing import NamedTuple, get_type_hints

from ...errors import Refused
from ...ir.analysis import RATES
from ...ir import types
from ...ir.nodes import Factor, Field, Landmark, Path

#: the rates a value changes at (`ir.analysis.RATES`), the slowest first
Rate = Enum("Rate", {r.upper(): r for r in RATES})
#: beside a region's rates, the keys of its `entry` and of its `search` where
#: prepare keeps their nodes
ENTRY, SEARCH = Enum("Once", {"ENTRY": "entry", "SEARCH": "search"})


def initialize(obj, **kw) -> None:
    """Set the normalized fields of a frozen plan record at construction."""
    for k, v in kw.items():
        object.__setattr__(obj, k, v)


#: the counts a plan may name; a new one is registered here, in the source: a space's
#: rows, and over a batch's block sets (`extent.Layout`) their blocks, those squared,
#: the rows its placed field's reads reach, those of them with a component free
#: in some phase, those its own holds do not hold whole, and how many more rows
#: read them than they are
COUNTS = MappingProxyType(
    {
        "size": lambda env, space: env.size(space),
        "slots": lambda env, batch: env.layout(batch).slots(),
        "pairs": lambda env, batch: env.layout(batch).pairs(),
        "placed": lambda env, batch, reads: env.layout(batch).placed(reads),
        "freed": lambda env, batch, reads, f: env.layout(batch).freed(reads, f),
        "moving": lambda env, batch, reads, f: env.layout(batch).moving(reads, f),
        "shared": lambda env, batch, reads, at: env.layout(batch).shared(reads, at),
    }
)


@dataclass(frozen=True)
class Count:
    kind: str
    args: tuple = ()

    def __post_init__(self):
        if self.kind not in COUNTS:
            raise ValueError(f"no count {self.kind!r} (COUNTS: {sorted(COUNTS)})")

    def at(self, env) -> int:
        count = COUNTS[self.kind]
        v = count(env, *self.args)
        if type(v) is not int or v < 0:
            raise ValueError(
                f"the count {self.kind}{self.args} = {v!r}, not an int >= 0"
            )
        return v


@dataclass(frozen=True, eq=False)
class Extent:
    terms: tuple = ()

    def __post_init__(self):
        terms = tuple((c, tuple(fs)) for c, fs in self.terms)
        for c, fs in terms:
            if not (type(c) is int and c >= 0) or not all(
                isinstance(f, Count) for f in fs
            ):
                raise ValueError(f"Extent term {c!r} x {fs!r}: an int >= 0 x counts")
        initialize(self, terms=terms)

    @staticmethod
    def of(x) -> Extent:
        if isinstance(x, Extent):
            return x
        if type(x) is int:
            return Extent(((x, ()),))
        if isinstance(x, Count):
            return Extent(((1, (x,)),))
        raise TypeError(f"an extent of {x!r}: an int, a Count or an Extent")

    def __add__(self, other) -> Extent:
        return Extent(self.terms + Extent.of(other).terms)

    __radd__ = __add__

    def __mul__(self, other) -> Extent:
        o = Extent.of(other)
        return Extent(tuple((a * b, f + g) for a, f in self.terms for b, g in o.terms))

    __rmul__ = __mul__

    def at(self, env) -> int:
        return sum(c * math.prod(f.at(env) for f in fs) for c, fs in self.terms)


#: a buffer's entry type: its NumPy name
Dtype = Enum(
    "Dtype",
    dict(F32="float32", F64="float64", I32="int32", I64="int64", U8="uint8")
    | dict(I16="int16", F16="float16"),
)
Sum = Enum("Sum", "ONCE ATOMIC ORDERED")


def _record(name: str, eq: bool = True, /, **fields) -> type:
    """The frozen record `name` of `fields`: each its type, or (its type, its
    default)."""
    rows = [(k, *v) if isinstance(v, tuple) else (k, v) for k, v in fields.items()]
    return make_dataclass(name, rows, frozen=True, eq=eq)


Values = _record("Values", field=Field)
DataRows = _record("DataRows", field=Field)
Mask = _record("Mask", field=Field)
Rows = _record("Rows", factor=Factor, cols=tuple)
Pivots = _record("Pivots", field=Field)
Blocks = _record("Blocks", batch=object, rank=int)
Reduced = _record("Reduced", rank=int, columns=tuple)


@dataclass(frozen=True)
class ReducedProduct(Reduced):
    """An elimination's contribution in reduced coordinates, over its input batch."""

    batch: object


Scalar = _record("Scalar", name=str)
Resource = _record("Resource", kind=str)
Hoisted = _record("Hoisted", factor=Factor, space=object, nodes=tuple)


@dataclass(frozen=True, eq=False)
class Buffer:
    """What a node reads or writes: its `port`, the `block` each of its entries holds
    and their `dtype`."""

    port: object
    block: tuple = ()
    dtype: Dtype = Dtype.F64
    sum: Sum = Sum.ONCE


@dataclass(frozen=True)
class Gather:
    """The rows of `buffer` an observation reads: along `path` from its space."""

    buffer: Buffer
    path: Path


Stage = _record("Stage", field=Field, free=tuple)

B, T = Buffer, tuple
#: a field no plan without a row-form stage fills
NONE, UNSET = (T, ()), (object, None)
Refresh = _record("Refresh", False, gathers=T, out=Gather)
Linearize = _record(
    "Linearize",
    False,
    factors=T,
    gathers=T,
    fixed=T,
    eliminate=object,
    damping=B,
    scale=object,
    rows=T,
    direct=T,
    pivots=object,
    cost=B,
    form=object,
    stored=T,
    stages=NONE,
    stage_masks=NONE,
    references=NONE,
    gradients=NONE,
    records=NONE,
    raws=NONE,
    raw=UNSET,
    out=NONE,
)
Products = _record("Products", False, rows=T, pivots=B, out=T, solved=B)
Map = _record(
    "Map",
    False,
    field=Field,
    placement=object,
    maps=T,
    columns=T,
    products=T,
    direct=T,
    out=T,
    arm=str,
    narrow=bool,
)
Pushforward = _record(
    "Pushforward", False, field=Field, placement=object, maps=T, step=B, out=B
)
Assemble = _record(
    "Assemble",
    False,
    products=T,
    direct=T,
    system=B,
    gradient=B,
    diagonal=B,
    raw=B,
    stages=NONE,
    raws=NONE,
)
Stop = _record(
    "Stop",
    False,
    values=T,
    raw=object,
    pivots=T,
    masks=T,
    before=T,
    out=B,
    closing=object,
    stages=NONE,
    gradients=NONE,
    raws=NONE,
)
Damp = _record("Damp", False, system=B, diagonal=B, scale=B, damping=B, out=T)
Factorize = _record("Factorize", False, damped=B, mask=T, out=B, kind=str, solved=B)
Solve = _record(
    "Solve", False, factor=B, gradient=B, added=B, step=B, decrease=B, solved=B
)
Backsub = _record(
    "Backsub",
    False,
    rows=T,
    pivots=object,
    step=object,
    out=B,
    decrease=B,
    solved=B,
    stages=NONE,
    steps=NONE,
)
Retract = _record(
    "Retract",
    False,
    field=Field,
    values=B,
    step=B,
    mask=object,
    out=B,
    norms=T,
    stages=NONE,
)
Evaluate = _record("Evaluate", False, factors=T, gathers=T, fixed=T, merit=B, stored=T)
Sample = _record(
    "Sample",
    False,
    fields=T,
    values=T,
    steps=T,
    masks=T,
    alpha=B,
    trial=T,
    factors=T,
    gathers=T,
    fixed=T,
    sampled=T,
    stages=NONE,
)


class Loop(NamedTuple):
    """The numbers of a solve's loop, each a buffer: the two it fills before a sweep
    (`damping`: 1 / the radius; `solved`: no plan node failed yet), then what the sweeps
    sum for its decision, and the closing gradient of the phase before (`g_prev`)."""

    damping: Buffer
    solved: Buffer
    cost: Buffer
    merit: Buffer
    decrease: Buffer
    g_max: Buffer
    x_sq: Buffer
    step_sq: Buffer
    g_prev: Buffer

    @classmethod
    def new(cls) -> Loop:
        return cls(*(Buffer(Scalar(n)) for n in get_type_hints(cls)))


@dataclass(frozen=True)
class Decision:
    """A rule's choice at prepare: the count it read, the thresholds it read it against
    (the arch's row, else the default's; None: neither shipped, so the fallback) and
    the alternative kept."""

    rule: str
    arch: str
    count: int
    thresholds: tuple | None
    index: int


@dataclass(frozen=True, eq=False)
class Rule:
    """`holds`: per alternative, the largest count at which it holds (None, or past the
    tuple: at any count)."""

    name: str
    count: Extent
    thresholds: tuple = ()
    default: tuple = ()
    holds: tuple = ()

    def __post_init__(self):
        rows, default = tuple((a, tuple(ts)) for a, ts in self.thresholds), self.default
        initialize(
            self, count=Extent.of(self.count), thresholds=rows, default=tuple(default)
        )
        initialize(self, holds=tuple(self.holds))
        archs = [a for a, _ in rows]
        ok = self.name and len(set(archs)) == len(archs)
        ok = ok and all(h is None or type(h) is int and h >= 0 for h in self.holds)
        for a, ts in (*rows, *((("every arch", self.default),) if default else ())):
            ok = ok and type(a) is str and a and ts and list(ts) == sorted(ts)
            ok = ok and all(type(t) in (int, float) and math.isfinite(t) for t in ts)
        if not ok:
            raise ValueError(f"invalid rule {self.name!r}: {rows}, {self.default}")

    def rows(self) -> tuple:
        """Every row of thresholds: each arch's, the default's."""
        return tuple(ts for _, ts in self.thresholds) + (self.default,) * bool(
            self.default
        )

    def choose(self, env, arch: str, replayed: Decision | None = None) -> Decision:
        """The decision at `env`'s count on `arch`, or the `replayed` one: refused by
        name where its alternative does not hold at that count."""
        count, rows = self.count.at(env), dict(self.thresholds)
        ts = rows[arch] if arch in rows else self.default or None
        index = 0 if ts is None else sum(count >= t for t in ts)
        d = replayed or Decision(self.name, arch, count, ts, index)
        most = self.holds[d.index] if d.index < len(self.holds) else None
        if most is not None and count > most:
            at = f"{self.name}'s count is {count}"
            why = f"its alternative holds at a count of at most {most}, and {at}"
            raise ValueError(f"the decision {d.rule!r} = {d.index}: {why}")
        return d


@dataclass(frozen=True, eq=False)
class Menu:
    """The alternatives of one choice (each a run of nodes), `rule` choosing at
    prepare."""

    rule: object
    alternatives: tuple


def flat(nodes):
    """`nodes` with each `Menu` replaced by the nodes of its alternatives."""
    for n in nodes:
        if isinstance(n, Menu):
            yield from (m for alt in n.alternatives for m in flat(alt))
        else:
            yield n


@dataclass(frozen=True, eq=False)
class Region:
    """A phase's nodes by the rate they run at (`Rate.STEP`: at every linearization
    point; `Rate.CANDIDATE`: at every candidate step). `entry`: the nodes run once
    before them, at the values and under the holds the phase run before left: that
    phase's step once more (its own nodes, as prepare decided them), its Stop the
    closing gradient (`Loop.g_prev`). Empty but where the phase holds what that one
    moved, whose gradient its own columns do not carry. `search`: the nodes run at
    each trial point of a projected line search (a `Sample`). Empty where the
    solver asks for none, or the phase moves no field with a box. `columns`: the
    phase's free retained columns ((field, its free components), ...), a boundary's
    included: those of its reduced system (none: it has none)."""

    phase: int | None
    at: dict
    entry: tuple = ()
    search: tuple = ()
    columns: tuple = ()

    def lanes(self) -> str | None:
        """None where each row of the phase's eliminated fields is a lane of its own:
        every retained column held (`columns`: none, no reduced system), only scalar
        landmarks eliminated (one stored and one tangent component a row, no row-form
        stage) and every factor reading one of them (its cost a lane's). Else why
        not. The one proof the points cover's selection and admission and the
        per-landmark trust region's lowering read."""
        if self.columns:
            names = ", ".join(sorted({f.label or "a field" for f, _ in self.columns}))
            return f"the phase frees columns of {names}: a reduced system"
        lin = [
            n for ns in self.at.values() for n in flat(ns) if isinstance(n, Linearize)
        ]
        if not any(n.eliminate is not None for n in lin):
            return "the phase eliminates no field"
        for n in lin:
            e, labels = n.eliminate, ", ".join(f.label or "?" for f in n.factors)
            if e is None:
                return f"the factor {labels} reads no eliminated landmark"
            width = (len(types.storage(e.type)), types.tangent(e.type))
            if not isinstance(e, Landmark) or width != (1, 1) or n.stages:
                why = f"{e.label or 'a field'} is not a scalar landmark"
                return f"{why} (storage and tangent widths {width}, no stage)"
        return None


@dataclass(frozen=True, eq=False)
class Graph:
    """`inputs`: the buffers a solve fills (values, data rows, masks); `loop`: its
    loop's numbers; `regions`: one per phase."""

    inputs: tuple
    loop: Loop
    regions: tuple


@dataclass(frozen=True, eq=False)
class LogicalPlan:
    """A problem lowered under a `schedule` and the trust region's settings `solver`:
    its `graph` (None where the lowering refused: `refused`, each a named `Refusal`)
    and its compile `key`."""

    graph: Graph | None
    schedule: object
    solver: object
    refused: tuple = ()
    key: str | None = None
    fields: tuple = ()
    placements: tuple = ()
    traces: dict | None = None
    factors: tuple = ()  # (original, lowered) across derived field cuts

    @property
    def complete(self) -> bool:
        """Nothing refused: the plan's nodes lower the whole problem (else prepare
        refuses it)."""
        return not self.refused

    def same_structure(self, other: LogicalPlan) -> bool:
        """Compare explicit compile keys for explanations. Equality stays identity."""
        return self.key is not None and self.key == other.key

    def require_complete(self) -> None:
        if self.refused:
            raise Refused(self.refused)
