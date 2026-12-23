# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The implementations of the plan's nodes: what executes a run of node kinds as one.
The torch evaluators (`plan.torch`) implement every node kind alone and are the plan's
meaning; a generator registers what it builds for the runs it covers.

    Implementation(name, covers, build, accepts, cost, ordered, prepare, version,
                   on_request, honours, stages, admit, brings, admitted, statistics,
                   rows)
        covers    the run of node kinds it executes as one
        build(nodes, plan)   what it built for `nodes` of `plan`: the torch evaluators a
                  run(bufs, env), a generator its kernel's text (None: it prints
                  none)
        accepts(nodes)   None, or by name what of `nodes` it does not run
        cost(nodes, cls, storage)   the `Cost` of one block set of the class `cls`
                  under the schedule's `storage` (None: it holds its nodes' own
                  buffers and streams nothing)
        ordered   whether the sums its programs share run in a fixed order (None:
                  it shares none, or runs either way; a callable: of the architecture,
                  None on the host's lowering)
        prepare(nodes, *, plan, env, buffers, cache)   the `plan.buffers.Launch` of
                  `nodes` over the registered buffers, made at prepare (None: no
                  device runs it)
        admit(nodes, *, plan, env, buffers)   its admission of
                  `nodes`, made for every run of the plan before any is prepared:
                  each refusal that reads the hints, its record, the architecture or
                  the plan's structure, nothing compiled or allocated -> the buffers
                  its launch will keep apart (`Launch.private`, a frozenset), which
                  the plan refuses another run touching, then checks the launch's
                  against (None: it refuses nothing before its prepare and keeps
                  nothing apart)
        admitted(nodes, *, plan, env, buffers)   once every run
                  of the plan is admitted: one call a class (`named`), `nodes` every
                  node of its runs, for each refusal no one run's admission makes (a
                  hint that none of them reads; None: none)
        version   the sha of the text it builds ("": none), named by a default
        on_request   offered where a hint's `use`, a declared default or a
                  selected implementation's `brings` names it (`plan.select`), never
                  tried in the registry's order (a cover without candidates, `choose`
                  without a name); "run": offered on its own run alone, where a
                  hint's `use` or a declared default names it there; False:
                  tried in that order
        honours   the schedule options off their defaults it serves, (("Section.field",
                  the values, None: any), ...); one no run of a cover honours is
                  refused (`plan.cover.honoured`)
        stages    whether it runs a node of a row-form stage (`plan.nodes.Stage`);
                  "run": where a request names it on that run alone (a hint's
                  `use`, `plan.cover.requested`; a default and a companion never
                  do)
        admits(nodes, requested=False)   None, or by name what of `nodes` it does
                  not run: a row-form stage where it runs none (`requested`: a
                  request names it on its run, or `choose` does), else its
                  `accepts`. The one question a cover and a choice ask
        brings    ((covers, name), ...) offered when this implementation is selected,
                  after explicit choices on overlapping runs (`plan.select`), with
                  a fallback when the brought implementation does not accept. Every
                  selected run has its structural admission before any prepare
        statistics(launch, node, landmarks)   of a Linearize
                  `node` of its run and the launch its prepare made for it: what adds
                  the landmark statistics of the factors it linearizes, run(sums, bufs,
                  env, held), into `sums` ({landmark of `landmarks`: (6, N) fp64, the
                  rows `plan.torch.STATISTICS`}) at the registry's committed values
                  (`held`: {landmark: (N,) bool}). THE RULE: a factor's statistics
                  are computed by the implementation that linearizes it, from the
                  description, in the arithmetic and on the storage of its
                  linearization. Made at the first request, before the solve that
                  asks: it compiles there and refuses by name there what it does not
                  build. None: it offers none, and a query of a plan where it
                  linearizes a factor of a landmark is refused by name before the
                  solve (`PlanStages.check_statistics`); its solves are untouched
        rows(launch, env, node, k, bufs, pending, at, fields, dtype)   of a run
                  holding an Evaluate: the row query of a factor it
                  evaluates (`Prepared.residuals`), {field: tensor} of `fields` of
                  "r", "valid", "weight", "rho1", "cost" (`plan.torch.rows`' meaning)
                  at the buffers `bufs` maps, each row written once. None: the
                  plan's torch evaluator answers it (`PlanStages.residuals`)
        state     the physical state its runs share with others (`physical`):
                  runs of one state are one program's, its setup, the buffers it
                  keeps apart and its internal product ports. "": its own (`named`);
                  a generated class's covers declare their registration's, which a
                  rename keeps
        eliminates(elimination)   on a run holding a Linearize, None where it
                  serves that `Elimination` of a problem, else why not: what its
                  admission refuses of the elimination's shape, asked before anything
                  is built (`plan.select.eligible`). None: it declares no elimination
        product_ranks  ranks of the reduced product ports a producer writes or an
                  assembly accepts, in order: system, gradient, diagonal, raw gradient
    Elimination(field, width, factors, free, nodes, region, sized)   an elimination
                  of a problem's logical plan: the pivot's field and tangent width, the
                  factors on it, the free one-row shared fields it reduces onto, its
                  run's nodes (the Linearize, its Products, the Assemble or Map that
                  takes them) and its phase's region (`Region.lanes`). `sized` False:
                  a declaration's, no size read: `free` the shared fields that may
                  have one row (an implementation serves it with any of them, or none)
    register(impl, last=False)   `last`: the one tried after every other (torch)
    registered(last=True, requested=False)   every one in the order tried (`last`
                  False: but those; `requested` False: but those offered on
                  request)
    serving(nodes)   ((implementation, its `admits`), ...) of those covering `nodes`
    choose(nodes, name=None)   the implementation `name` (None: the first that
                  accepts, of those not offered on request)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..errors import Refusal, Refused


@dataclass(frozen=True)
class Cost:
    """The bytes a run holds per block set of one class, array by array: `held` over
    the solve, `chunked` while its chunk runs (a chunk's arrays lie in one arena, each
    aligned to `align`), `products` formed beside the chunk (each with a sum of 1 /
    `splits` of it). `rules`: what the implementation decides of the class by a count,
    ((its name, the class's count, the thresholds it reads it against), ...): prepare
    decides each (`plan.receipt.Receipt.sized`)."""

    held: tuple
    chunked: tuple
    products: tuple
    align: int
    splits: int
    rules: tuple = ()
    temporary: tuple = ()

    def arena(self, sets: int) -> int:
        """The arena's bytes of a chunk of `sets` sets."""
        return sum(-(-sets * b // self.align) * self.align for b in self.chunked)

    def made(self, sets: int) -> tuple:
        """Each allocation the products of `sets` sets take."""
        return tuple(
            x for b in self.products for x in (sets * b, sets * b // self.splits)
        ) + tuple(sets * b for b in self.temporary)

    @property
    def per_set(self) -> tuple:
        """(arena, products): one set's, the pair `plan.extent.chunks` reads."""
        return self.arena(1), sum(self.made(1))


@dataclass(frozen=True)
class Implementation:
    name: str
    covers: tuple
    build: Callable | None = None
    accepts: Callable = lambda nodes: None
    cost: Callable | None = None
    ordered: bool | None | Callable = None
    prepare: Callable | None = None
    version: str = ""
    on_request: bool | str = False
    honours: tuple = ()
    stages: bool | str = False
    admit: Callable | None = None
    brings: tuple = ()
    #: Distinct buffers this run will hold at their specified sizes through prepare.
    allocated: Callable | None = None  # absent unless declared or sized by a launch
    #: (Registered BufferSpecs, extra BufferSpecs live during this phase).
    peak: Callable | None = None
    #: (nodes, *, plan, env, specs) -> held BufferSpecs measured on the device once the
    #: rest of the plan's count is admitted (a library's own memory, cuDSS's analysis):
    #: counted with it and reported as `peak`'s held are, cold or warm
    measured: Callable | None = None
    admitted: Callable | None = None
    registration_choices: str = ""
    statistics: Callable | None = None
    rows: Callable | None = None
    eliminates: Callable | None = None
    product_ranks: tuple = ()
    #: (request, env, general=False) -> a compatible phase bundle, or None.
    #: First preserve the producer's structural family; general admits alternatives
    #: when explicitly requested or when that family cannot publish the contribution.
    contribution: Callable | None = None
    #: Another cover sharing this implementation's physical state, if declared.
    companion: Callable | None = None
    # A requested assembly may assign concrete implementations by phase node.
    assign: Callable | None = None
    #: Logical-plan contribution bundle, proposed without inspecting scene values.
    declaration: Callable | None = None
    state: str = ""
    #: what a report says it runs: its executor and arithmetic (`described`)
    about: str = ""

    @property
    def physical(self) -> str:
        """The physical state its runs share (`state`, else its own `named`)."""
        return self.state or self.named

    @property
    def named(self) -> str:
        """`name@version`, as EXPLAIN, a receipt and a default name it (the name
        alone for one registered without a version)."""
        return f"{self.name}@{self.version}" if self.version else self.name

    def admits(self, nodes: tuple, requested: bool = False) -> str | None:
        if any(getattr(n, "stages", ()) for n in nodes):
            if not self.stages:
                return "a row-form stage"
            if self.stages == "run" and not requested:
                return "a row-form stage, run where its run names it"
        return self.accepts(nodes)


@dataclass(frozen=True)
class Elimination:
    field: str
    width: int
    factors: int
    free: tuple
    nodes: tuple
    region: object = field(default=None, compare=False, repr=False)
    sized: bool = True


def precision(operations) -> str:
    """The arithmetic and destination types of a record's `operations`, in words."""
    words = {"f16": "half", "f32": "single", "f64": "double"}
    kinds = {t for _, op in operations for t in (op.arithmetic, op.shared)}
    named = [w for t, w in words.items() if t in kinds] or ["double"]
    return " and ".join(named) + " precision"


def described(implementations, device) -> str:
    """What runs a scene, from the `about` each of its implementations declares (its
    name where it declares none), on `device`."""
    impls = {id(i): i for i in implementations}.values()
    said = dict.fromkeys(getattr(i, "about", "") or i.name for i in impls)
    return f"{'; '.join(said)} on {device}"


#: the registered ones, in the order tried: ([each generator's], [those tried last])
_REGISTERED: tuple = ([], [])


def register(impl: Implementation, last: bool = False) -> Implementation:
    every = sum(_REGISTERED, [])
    if any((i.name, i.covers) == (impl.name, impl.covers) for i in every):
        raise ValueError(f"{impl.name!r} is registered for {impl.covers}")
    _REGISTERED[last].append(impl)
    return impl


def registered(last: bool = True, requested: bool = False) -> tuple:
    every = _REGISTERED[0] + _REGISTERED[1] * last
    return tuple(i for i in every if requested or not i.on_request)


def serving(nodes: tuple, name: str | None = None) -> tuple:
    kinds, every = tuple(map(type, nodes)), sum(_REGISTERED, [])
    return tuple(
        (i, i.admits(nodes, i.name == name)) for i in every if i.covers == kinds
    )


def choose(nodes: tuple, name: str | None = None) -> Implementation:
    got = [
        (i, why)
        for i, why in serving(nodes, name)
        if (i.name == name if name is not None else not i.on_request)
    ]
    for impl, why in got:
        if why is None:
            return impl
    kinds = " + ".join(type(n).__name__ for n in nodes)
    why = "; ".join(f"{i.name}: {w}" for i, w in got) or "none is registered"
    what = "an implementation" if name is None else f"the implementation {name!r}"
    change = "choose a registered one that runs them"
    raise Refused([Refusal("not_built", kinds, what, why, change)])


__all__ = [
    "Cost",
    "Elimination",
    "Implementation",
    "choose",
    "register",
    "registered",
    "serving",
]
