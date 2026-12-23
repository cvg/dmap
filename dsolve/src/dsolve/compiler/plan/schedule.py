# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A schedule: how a problem is solved, never what. Which fields are eliminated, how
the nodes run (`Execution`) and where their rows live (`Storage`). A choice it leaves
None is its rule's: the lowering leaves a menu there, which prepare decides by a count.
Eliminating a scalar field brings the scalar safeguard with it (`solver.lm`), so a
plan under a schedule equals the torch one under the same schedule: a retained field's
step differs from its eliminated step by the safeguard alone.

    Schedule(eliminate, execution, storage, replays)
    Schedule.replay(receipt)    the same schedule, each menu decided as `receipt` says
    Schedule.orders()           the schedules prepare tries in turn (`PROPOSED`)
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from enum import Enum

from ...ir.analysis import TABLES, leaves
from ...ir.nodes import At, Derived, Factor, Path
from ...solver.linear import SOLVES, SPARSE_SOLVES
from .nodes import initialize

#: the orders the default elimination proposes, in the order prepare tries them
#: (`runtime.prepared`): injective table paths nested (TABLES), then the pivots alone
PROPOSED = (TABLES, None)


@dataclass(frozen=True)
class Proposed:
    """The default elimination order: `order` proposed (`Schedule.orders`), which no
    caller's word is (one asked, "tables" too, is kept or refused by name). `lower`
    and `cut` read it as `order`: a plan and its receipt record the order taken."""

    order: str = TABLES


#: the choice values, each with its word
Gram = Enum("Gram", {"IEEE": "ieee", "TF32X3": "tf32x3"})
FactorKind = Enum("FactorKind", {n.upper(): n for n in SOLVES + SPARSE_SOLVES})
Batching = Enum("Batching", "KEYED PAIRWISE")
_PLACEMENTS = ("shared_row", "frozen", "per_camera", "per_image")
Placement = Enum("Placement", {w.upper(): w for w in _PLACEMENTS})
DerivedPlacement = Enum(
    "DerivedPlacement", {w.upper(): w for w in ("source", "image", "cut")}
)
SOURCE, IMAGE = DerivedPlacement.SOURCE, DerivedPlacement.IMAGE


def _windowed(field) -> bool:
    """A derived field whose expansion reads one source field at more than one row."""
    sources = [a.field for a in leaves(At(field, Path(field.space)))]
    return len(sources) != len(set(sources))


Views = Enum("Views", "ALL ACTIVE AUTO")  # (main's values: a pickled plan loads)
System = Enum("System", {"DENSE": "dense", "BLOCK_CSR": "block_csr", "AUTO": "auto"})


def _plain(v):
    """A setting as plain data: a choice its word, a tuple a list, a field its label,
    else its repr."""
    if isinstance(v, Enum):
        return v.name.lower()
    if isinstance(v, tuple):
        return [_plain(x) for x in v]
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return getattr(v, "label", None) or repr(v)


@dataclass(frozen=True)
class Execution:
    """How the nodes run: the Gram dot's input precision of a keyed elimination (its
    rule: `keyed.TF32X3`), whether one computes a phase's free columns alone
    (`keyed.THETA_NARROW`), the reduced system's factor (`solver.linear.FP32IR_MIN`,
    by the program's columns: one factor over the solve);
    `ordered`: each sum several programs share runs in a fixed order (else in
    the hardware's; None: as `deterministic`, which runs every one ordered: the
    two cannot disagree, `deterministic` with `ordered=False` is refused);
    `unfused`: the covers switched off, each by its name (`cover.Run.name`: its
    nodes then run apart). Then what the stage that takes it reads: `capture`, the
    `refinement` of an fp32 factor, and whether the solve is to replay bitwise.
    capture="require_graph" selects device scalars for generated runs and requires a
    CUDA graph-capable cover. The default "graph" uses capture when the selected
    launches already support it."""

    gram: Gram | None = None
    narrow: bool | None = None
    factor: FactorKind | None = None
    ordered: bool | None = None
    unfused: tuple = ()
    capture: str = "graph"
    refinement: str = "fixed"
    deterministic: bool = False

    def __post_init__(self):
        if self.ordered is None:
            initialize(self, ordered=self.deterministic)
        elif self.deterministic and not self.ordered:
            raise ValueError(
                "Execution(deterministic=True, ordered=False): a solve that replays "
                "bitwise runs every shared sum in a fixed order (drop ordered=False)"
            )


@dataclass(frozen=True)
class Storage:
    """Where the rows live. `batch`: an elimination's block sets keyed by a join's key
    where the analysis proves they split by it (else one per row), or always one per
    row; `placement` of the block a keyed elimination reads through a map, None: by
    the block's rows at prepare (`keyed.forms`); `reduced`: the reduced system's storage
    (None for dense, "auto" to decide for each scene); `workspace_bytes`:
    the bytes an elimination's rows and their products may hold at a time, its block
    sets streamed in chunks under it (`extent.chunks`; None: every class whole)."""

    batch: Batching = Batching.KEYED
    placement: Placement | None = None
    reduced: System | None = None
    workspace_bytes: int | None = None

    def __post_init__(self):
        if isinstance(self.reduced, str):
            initialize(self, reduced=System(self.reduced))


@dataclass(frozen=True)
class Schedule:
    """`eliminate`: the fields eliminated, innermost first. None: every one the
    analysis can, each a pivot. "auto": those, and each variable nested in one
    (`ir.analysis.order`). "tables": those reached through an injective table path
    nested. The default, `Proposed()`, proposes "tables": prepare takes it where its
    plan is admitted with every request kept, else None (`PROPOSED`). A field before
    another that one factor reads with it is eliminated inside each observation's
    rows, the last is the pivot. `replays`: the receipt whose decisions prepare takes,
    each in place of its menu's rule (`receipt.decide`): the same choices at another
    size or on another card. At the default order it takes the receipt's
    (`Receipt.order`): a replay proposes nothing."""

    eliminate: tuple | str | Proposed | None = field(
        default=Proposed(), metadata={"proposes": PROPOSED}
    )
    execution: Execution = Execution()
    storage: Storage = Storage()
    replays: object = None
    derived: tuple = ()
    mapping: str = "dense"
    narrow_mapping: bool | None = None

    def replay(self, receipt) -> Schedule:
        e = receipt.order if self.eliminate == Proposed() else self.eliminate
        return replace(self, replays=receipt, eliminate=e)

    def orders(self) -> tuple:
        """This, then at the default order each other one it proposes (a replay: the
        order `replay` gives it alone)."""
        if self.replays is not None or self.eliminate != Proposed():
            return (self if self.replays is None else self.replay(self.replays),)
        return (self, *(replace(self, eliminate=e) for e in PROPOSED[1:]))

    def placements(self, pb) -> tuple:
        """The placements a class proposes of `pb`'s derived fields a factor reads
        where this schedule names none, no order and no replay (`select.proposals`):
        those whose expansion reads rows of one source field more than once (a
        window, a spline's knots) at their IMAGE first, then this schedule, then every
        such read at its SOURCE, then at its IMAGE. Bounded: no subset is searched,
        each proposal is this schedule's choices and the cut pass proves it."""
        if self.replays is not None or self.eliminate != Proposed() or self.derived:
            return (self,)
        reads = {a.field: None for f in pb.of(Factor) for a in f.inputs}
        reads = [f for f in reads if isinstance(f, Derived)]
        windowed = [f for f in reads if _windowed(f)]
        out = [self]
        for placed, at in ((windowed, IMAGE), (reads, SOURCE), (reads, IMAGE)):
            if placed:
                out.append(replace(self, derived=tuple((f, at) for f in placed)))
        if windowed:  # (a window's IMAGE first)
            out.insert(0, out.pop(1))
        return tuple(dict.fromkeys(out))

    def describe(self) -> dict:
        """The schedule as plain data, as a Solution's provenance records it: its own
        fields, the storage's and the execution's, the execution's `reductions`
        "ordered", else "atomic" (the hardware's order)."""
        ex, st, own = self.execution, self.storage, ("execution", "storage", "replays")
        return {
            **{
                f.name: _plain(getattr(self, f.name))
                for f in fields(self)
                if f.name not in own
            },
            "replays": self.replays is not None,
            "storage": {
                **{f.name: _plain(getattr(st, f.name)) for f in fields(st)},
                "reduced": _plain(st.reduced or System.DENSE),
            },
            "execution": {
                "reductions": "ordered" if ex.ordered else "atomic",
                **{f.name: _plain(getattr(ex, f.name)) for f in fields(ex)},
            },
        }
