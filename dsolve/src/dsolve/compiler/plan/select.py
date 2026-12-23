# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Selection: per run of a plan the implementation that serves it (`cover.cover`), each
choice with its source for EXPLAIN.

    Hints(use, forbid, schedule)   an expert's choices, each refused by name when it
                does not apply
    class_key(pb, solver)   the problem's class: its structure and the trust region's
                settings given before the data, no size and no schedule
    statistics(pb, env)   the problem's counts, as EXPLAIN states them
    known(hints)   refuse an implementation the hints name that none is registered by
                (`prepare`'s admission)
    declared(arch)  the USE of each registered generated class that declares an
                elimination (`Implementation.eliminates`), in the registry's order:
                the defaults its covers declare (none on the CPU)
    eliminations(plan, env)   the logical plan's eliminations, each an `Elimination`
                (its field, pivot width, factors on the pivot, free shared rows and
                the run's nodes)
    eligible(use, wants, schedule, arch)   None where a declared USE serves every
                elimination by its declarations, the schedule (`cover.unserved`) and
                the reduced system's storage, else why not: read before anything of
                the class is built, never a name
    select(pb, solver, arch, hints=None, *, recipe=False, env=None, cls=None)
                -> Selection(source, candidates, prefer, said)
                (`cls`: the problem's class key where the caller made it)
                the implementations in the order tried (imported here, `imported`: no
                caller imports them for their registration) less the hint's
                `forbid`, those offered on request only that neither names
                (`Implementation.on_request`: `said` lists them) and the parts
                of a fused run neither names (`FUSED`), a cover offered on its run
                alone (`on_request` "run") where neither names it there, and per
                run name
                the implementation a hint (strict) or a declared default names, then
                its `Implementation.brings` on runs neither names (non-strict)
    proposals(...)  the same arguments -> (default, Selection): a recipe's declared
                classes where no hint names an implementation or the class to forbid
                (`declared`), the `eligible` ones (an ineligible one's reason said;
                one refused at its build: the next tried), then
                (None, the selection without a default),
                then the bundles implementations declare off the plan, where no
                hint names an implementation, eligible as those (after
                it: theirs only where it is refused at its build),
                then (`REQUESTS`, that of the hint's
                requests alone: an implementation it names offered on the runs it
                names it for alone, no companion brought), each made when called
                (its refusal then): `select` is the first. Each is a proposal, which
                `prepare` takes only where its whole outcome holds
                (`runtime.prepared`), and a class where its plan is covered and
                its scenes built (`runtime.compiled_class`). A class's (`declared_classes`)
                declared ones read no size (`Elimination.sized`) and come before the
                selection without a default, its bundles too (torch, the general
                fallback, after what is declared); the process's own
                (`declared_first` False, `tiers.default`) proposes the first
                declared one alone, at the hint's placement and judged with no size
                read (an elimination whose products another run takes: none), then as
                `prepare`. `generated_only`: the declared ones and the bundles alone,
                the selection without a default alone where a hint names an
                implementation
    covered(selection, covers)   a hint's `use` that named no run of the plan: refused
    unread(selection, refused)   a plan's refusal before its cover, with the hint's
                requests it refuses named
    lines(covers)    EXPLAIN's run lines: phase, rate, run, implementation, source

Sources: `declared default <class>`, `default <rule>`, `hint <what>`, `derived` (one
implementation covers the node). A default names each run's implementation with its
version (`name@version`, `Implementation.named`: the name alone for one registered
without a version, as EXPLAIN's lines and a receipt's runs name it).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cache, partial
from textwrap import shorten
from types import MappingProxyType

from ...errors import Refusal, Refused
from ...ir.nodes import Factor, Var
from ...ir import types
from dsolve.compiler.kernel.cache import key
from dsolve.compiler.registry import Elimination, registered
from .cover import reader, requested, stored, unserved
from .lower import lower, settings
from .nodes import Assemble, Factorize, Linearize, Map, Menu, Products
from .schedule import Schedule, System


#: the kinds of an elimination's fused run. An implementation offered on request that
#: covers a PART of it (its elimination without its assembly, or its assembly alone),
#: where its name covers the whole run too, is tried with that cover only where a hint
#: or row names it on a run holding a fused kind. Named on another kind (a damping, a
#: back-substitution, a merit) it has the covers it had without the parts, and the
#: torch stages run the elimination of a plan whose assembly is not its own (a mapping
#: between them). A class without the whole run keeps its covers
FUSED = frozenset(("Linearize", "Products", "Assemble"))


def imported() -> None:
    """Every site's implementations registered: a module registers its own once, when
    imported (the torch evaluators, then the generator)."""
    from . import torch  # noqa: F401
    from dsolve.compiler.generator import classes as implementation  # noqa: F401


def _refuse(where: str, asked: str, why: str, change: str):
    raise Refused([Refusal("not_built", where, asked, why, change)])


@dataclass(frozen=True)
class Hints:
    """`use`: {run name: implementation name}; `forbid`: the implementation names never
    chosen; `schedule`: the fields of a schedule an expert sets
    (`schedule.Schedule`). Use {"Assemble": "holistic"} for a scalar star with
    sparse eliminations or a co-indexed, quadratic observation on retained columns."""

    use: object = field(default_factory=dict)
    forbid: frozenset = frozenset()
    schedule: object = None


@dataclass(frozen=True)
class Default:
    """A registered class's own USE, declared by its covers (`declared`), for the
    problem class `cls` on `arch`. `plan`: the schedule proposed with it
    (`Schedule.placements`), None: the hint's."""

    cls: str
    arch: str
    use: tuple
    plan: object = None

    @property
    def source(self) -> str:
        at = "" if self.plan is None else f" at {_placed(self.plan.derived)}"
        return (
            f"declared default {self.use[0][1]} for {self.cls[:8]} on {self.arch}{at}"
        )


def _placed(derived) -> str:
    """A schedule proposal's placements, as a receipt names them."""
    return ", ".join(f"{f.label or type(f).__name__} {at.value}" for f, at in derived)


@dataclass(frozen=True)
class Selection:
    source: str
    candidates: tuple
    prefer: object
    said: tuple = ()
    forbid: frozenset = field(default=frozenset(), kw_only=True)


def class_key(pb, solver) -> str:
    return key("class", pb, settings(solver))


def statistics(pb, env) -> dict:
    """ "observations": the factors' rows; "columns": the fields' tangent columns."""
    rows = sum(env.size(f.space) for f in pb.of(Factor))
    cols = sum(env.size(v.space) * types.tangent(v.type) for v in pb.of(Var))
    return {"observations": rows, "columns": cols}


def _offered() -> tuple:
    """Every implementation in the order tried, the torch evaluators last."""
    return registered(requested=True)


def known(hints) -> None:
    """Refuse an implementation a hint names that none is registered by."""
    if not (hints.forbid or hints.use):
        return
    imported()
    names = {i.name for i in _offered()}
    unknown = sorted(set(hints.forbid) - names)
    unknown += sorted(set(dict(hints.use).values()) - names)
    if unknown:
        why, change = f"no implementation {unknown}", f"name one of {sorted(names)}"
        _refuse("Hints", ", ".join(unknown), why, change)


def storage_options(hints):
    """The fixed request and optional sparse proposal for both entry points.
    A replay uses its original storage, just as it uses its original order. A
    deterministic solve keeps dense.
    """
    s = hints.schedule
    if not isinstance(s, Schedule) or s.storage.reduced is not System.AUTO:
        return hints, None

    def option(system):
        storage = replace(s.storage, reduced=system)
        return replace(hints, schedule=replace(s, storage=storage))

    if s.replays is not None:
        fixed = option(s.replays.reduced)
        if s.storage.workspace_bytes is None and s.replays.workspace_bytes is not None:
            fixed = with_budget(fixed, s.replays.workspace_bytes)
        return fixed, None
    if s.execution.deterministic:
        return option(None), None
    return option(None), option(System.BLOCK_CSR)


#: a ladder step's first workspace budget, a share of the free memory, and the least
#: it halves to (`budgets`)
LADDER_SHARE, LADDER_FLOOR = 0.25, 256 * 2**20


def ladder(hints, tried_sparse=False) -> list:
    """The storages proposed again after a refusal by capacity, in order:
    the reduced system block_csr (`tried_sparse`: an auto storage's first proposal
    already was), then a workspace budget taken from the free memory (`budgets`). Each
    a (step, hints, budget) row: `budget` True where the step's budget is the free
    memory's. None where the caller fixed the storage: a replay, a reduced storage
    other than the default and auto, a budget. No class, preset or route is named: a
    step is proposed to every proposal the selection makes, and refused where a record
    does not honour it."""
    s = hints.schedule
    if s is not None and (not isinstance(s, Schedule) or s.replays is not None):
        return []
    s = Schedule() if s is None else s
    st = s.storage
    if st.workspace_bytes is not None or st.reduced not in (None, System.AUTO):
        return []

    def at(reduced):
        storage = replace(st, reduced=reduced, workspace_bytes=None)
        return replace(hints, schedule=replace(s, storage=storage))

    csr = System.BLOCK_CSR
    steps = [] if tried_sparse else [("block_csr", at(csr), False)]
    steps.append(("block_csr and a budget from the free memory", at(csr), True))
    return steps


def budgets(free: int):
    """The budgets a ladder step tries (`ladder`): `LADDER_SHARE` of `free` bytes,
    halved down to `LADDER_FLOOR`, each a multiple of 2 MiB."""
    w = int(LADDER_SHARE * free) >> 21 << 21
    while w >= LADDER_FLOOR:
        yield w
        w = w // 2 >> 21 << 21


def speed_windows(arch):
    """Target cross bytes under automatic sparse compact windowing."""
    if arch != "sm_120":
        return None

    # At 63.7M rows 118 windows stayed within 2% of 21. At 16.1M rows
    # 118/59/30/12 took 1.879/1.354/1.326/1.279 s for twenty iterations
    # (medians of three). Keep at least 230 MiB, just below the larger
    # run's measured target, unless the whole cross is smaller.
    def target(total):
        return min(total, max(230 << 20, -(-total // 118)))

    return target


@dataclass(frozen=True)
class WindowAim:
    """A speed target and the space its sums need. Keep the 2 MiB grid
    anchored at the full squares so packing them cannot enlarge the cross."""

    cross: int
    carried: int
    full: int

    def applies(self, pattern):
        """Keep the same kernels even when one window holds every row."""
        return pattern is not None and pattern.columns >= SPARSE_MIN_COLUMNS

    def budget(self):
        rounded = (self.full + self.cross + 2**21 - 1) >> 21 << 21
        return self.carried + (rounded - self.full)


def aimed(tries, aim):
    """Try the cover's speed target first, keeping the tighter fallback budgets."""
    if not tries or aim is None or aim.full + aim.cross < LADDER_FLOOR:
        return tries
    top = aim.budget()
    if top >= tries[0]:
        return tries
    return [top, *(w for w in tries if w < top)]


def least(refusals) -> int | None:
    """The least budget a refusal of the windows names (`plan.windows.plan`: its
    change "workspace_bytes >= N"), rounded up to 2 MiB, else None."""
    head = "workspace_bytes >= "
    for r in refusals:
        if r.where.startswith("Storage.workspace_bytes=") and r.change.startswith(head):
            n = r.change[len(head) :].split(",")[0].strip()
            if n.isdigit():
                return -(-int(n) >> 21) << 21
    return None


#: the share of the room between a budget's count and the free memory that its widened
#: budget takes (`wider`)
WIDEN_SHARE = 0.9
#: the share of the free memory a widened budget's count leaves at least, else it is
#: refused and aimed again below (`Prepared._widen`): the free memory moves between
#: the count and the check (8 MB of 25.4 GiB on eft_apartment's 3,924 views, OBSPH1
#: 2026-12-19), 64 MB at 24 GiB
WIDEN_SLACK = 0.0025
#: the widened budgets a step tries at most, each below the last one refused
WIDEN_TRIES = 3


def counted(refusals) -> int | None:
    """The device bytes a refusal by capacity of the plan's buffers counted (its
    request, "N bytes on ..."), else None."""
    for r in refusals:
        head = r.requested.split(" ", 1)[0]
        if r.where == "plan buffers" and head.isdigit():
            return int(head)
    return None


def wider(low: int, high: int, at_low, at_high, free: int) -> int | None:
    """The budget between `low`, admitted with `at_low` bytes counted, and `high`,
    refused by capacity with `at_high` counted, whose count on the line through the two
    takes `WIDEN_SHARE` of the room `free` - `at_low`, a multiple of 2 MiB: windows
    as wide as the memory allows, not the least (eft_apartment's 3,924 views ran
    13.6 s an iteration at the windows' least, 1.034 s at 4 GiB). None where the line
    gives no such budget."""
    if None in (at_low, at_high) or at_high <= at_low or free <= at_low:
        return None
    w = low + int(WIDEN_SHARE * (free - at_low) * (high - low) / (at_high - at_low))
    w = w >> 21 << 21
    return w if low < w < high else None


def with_budget(hints, budget: int):
    """`hints` with `budget` workspace bytes (the schedule's `Storage`)."""
    s = hints.schedule
    storage = replace(s.storage, workspace_bytes=budget)
    return replace(hints, schedule=replace(s, storage=storage))


# Below 500 seven-column images a solve gains at most about 0.15 s, and
# the paper's pose tables (at most 419 images) all stay dense. On the
# Eyeful apartment (RTX 4090) block CSR ties dense at 3588 columns.
SPARSE_MIN_COLUMNS = 3500
# Above these shares of stored entries a dense system is taken. The whole
# coupling buffer, RTX 5090: dense 5 and 6 % faster at 3588 and 5338 columns
# (.098, .092), block CSR 34 % faster at 7332 (.0812). At 11009 (.116) dense
# did not fit.
SPARSE_MAX_DENSITY = 0.08
LARGE_COLUMNS, LARGE_MAX_DENSITY = 6000, 0.12
# In windows (`speed_windows`) the sparse form is slower than dense on a dense
# pattern and takes a third of its memory. RTX 5090, 80 iterations, whole BA in
# s / peak GiB, dense and windows:
#   3944 columns, .207    4.24 /  6.80     5.78 / 2.79
#   6065 columns, .180    8.63 / 11.63    10.57 / 4.35
# Nothing denser is measured.
WINDOWED_MAX_DENSITY = 0.21
# A dense system past 32-bit element indexing, or past the device, takes
# block CSR whatever its density.
DENSE_MAX_ELEMENTS = 2**31


def choose(pattern, capacity=None, windowed=False):
    """Whether the scene favours sparse storage, and the counts that decided it.
    `capacity`: the device's bytes, which the dense system's FP64 matrix must fit.
    `windowed`: the sparse form would be made in windows."""
    if pattern is None:
        return False, "no reduced system"
    n = pattern.columns
    density = (2 * pattern.entries - n) / max(1, n * n)
    limit = LARGE_MAX_DENSITY if n >= LARGE_COLUMNS else SPARSE_MAX_DENSITY
    if windowed:
        limit = WINDOWED_MAX_DENSITY
    counts = (
        f"{n} columns (min {SPARSE_MIN_COLUMNS}), density {density:.3g} (max {limit})"
    )
    if n * n >= DENSE_MAX_ELEMENTS:
        return True, f"dense past 32-bit indexing, {counts}"
    if capacity is not None and 8 * n * n > capacity:
        return True, f"dense past the device's {capacity} bytes, {counts}"
    if n < SPARSE_MIN_COLUMNS:
        return False, f"too few columns, {counts}"
    if density > limit:
        return False, f"too dense, {counts}"
    return True, counts


def sparse_reason(error):
    """One line for provenance. An explicit sparse request keeps the full refusal."""
    r = error.refusals[0]
    return shorten(f"{r.where} {r.requested} — {r.reason}", width=200)


def sparse_request(hints):
    """Whether a plan request fixes the reduced storage to block CSR."""
    return (
        isinstance(hints.schedule, Schedule)
        and hints.schedule.storage.reduced is System.BLOCK_CSR
    )


def _storage_use(use, hints):
    """Replace default runs covered by the requested storage's factorization.
    Explicit pins always survive and are checked by the cover."""
    if not sparse_request(hints):
        return use
    for impl in _offered():
        if Factorize not in impl.covers or impl.name in hints.forbid:
            continue
        if not stored(impl, hints.schedule.storage.reduced):
            continue
        kinds = {k.__name__ for k in impl.covers}
        if any(kinds.intersection(r.split("+")) for r in hints.use):
            return use
        kept = tuple((r, i) for r, i in use if not set(r.split("+")) <= kinds)
        return (*kept, (_run(impl), impl.named))
    return use


def declared(arch: str) -> tuple:
    """The USE of each class offered on request that declares an
    elimination (`Implementation.eliminates`, which a companion such as a linear solve
    does not), in the registry's order: each run it is offered on, less the parts of
    another of its covers (a fused run's) and those offered on their own run alone
    (`on_request` "run"). Where it runs is `eligible`'s. None on the CPU, where no
    generated kernel runs (`runtime.prepared`)."""
    if arch == "cpu":
        return ()
    imported()
    classes = {}  # (a class: the covers of one physical state, `physical`)
    for i in _offered():
        if i.on_request is True:
            classes.setdefault(i.physical, {}).setdefault(frozenset(i.covers), i)
    out = []
    for impls in classes.values():  # (a cover registered twice: the first)
        if any(i.eliminates for i in impls.values()):
            runs = [i for k, i in impls.items() if not any(k < o for o in impls)]
            out.append(tuple((_run(i), i.named) for i in runs))
    return tuple(out)


def _run(impl) -> str:
    return "+".join(k.__name__ for k in impl.covers)


def _flat(nodes):
    for n in nodes:
        if isinstance(n, Menu):
            yield from (m for alt in n.alternatives for m in _flat(alt))
        else:
            yield n


def eliminations(plan, env) -> tuple:
    """The eliminations of the logical `plan` (`lower`), each an `Elimination` (an
    elimination whose products no one Assemble or Map takes: its run of the Linearize
    alone). `env` None: a declaration's, no size read (`Elimination.sized`)."""
    out = []
    for region in () if plan.graph is None else plan.graph.regions:
        nodes = [n for ns in region.at.values() for n in _flat(ns)]
        made = {n.pivots: tuple(n.out) for n in nodes if isinstance(n, Products)}
        for n in nodes:
            if not isinstance(n, Linearize) or n.eliminate is None:
                continue
            p = [m for m in nodes if isinstance(m, Products) and m.pivots is n.pivots]
            taken = [
                m
                for m in nodes
                if isinstance(m, (Assemble, Map))
                and made.get(n.pivots) in map(tuple, m.products)
            ]
            run, free = (n, *p[:1], *taken[:1]), ()
            if taken:
                m = taken[0]
                port = m.columns if isinstance(m, Map) else m.system.port.columns
                one = (
                    f
                    for f, cs in port
                    if cs and (env is None or env.size(f.space) == 1)
                )
                free = tuple(sorted((f.label or "x").replace(" ", "_") for f in one))
            width, field = types.tangent(n.eliminate.type), n.eliminate.label
            at = width, len(n.factors), free, run, region, env is not None or not taken
            out.append(Elimination(field, *at))
    return tuple(out)


def eligible(
    use, wants, schedule, arch, plan=None, *, generated_only=False
) -> str | None:
    """None where the generated class whose runs are `use` (a `declared` USE) serves
    a problem, from what each declares, before anything of it is built: each of the
    problem's eliminations (`wants`: `eliminations`, none: it serves none) is a run
    of the class's covers that admits it (`Implementation.admits`) and whose shape it
    declares it eliminates (`Implementation.eliminates`), and its runs with those
    they bring serve the `schedule` (`cover.unserved`; a reduced storage one of them
    does not hold: where one tried without a request holds it). A class that
    eliminates nothing serves a problem by a run that admits a row of the logical
    `plan` keeping no pivot. Else why not, which the selection says."""
    mine = [i for i in _offered() if (_run(i), i.named) in use]
    regions = () if plan is None or plan.graph is None else plan.graph.regions
    lone = [n for r in regions for ns in r.at.values() for n in _flat(ns)]
    lone = [n for n in lone if isinstance(n, Linearize) and n.eliminate is None]
    if not wants and all(
        i.covers != (type(n),) or i.admits((n,)) for n in lone for i in mine
    ):
        return "the problem eliminates no field"
    for want in wants:
        kinds = tuple(map(type, want.nodes))
        why = "no matching kernels" if generated_only else "no run of its covers it"
        for i in (i for i in mine if i.eliminates and _runs(kinds, mine, i)):
            why = i.admits(want.nodes[: len(i.covers)]) or i.eliminates(want)
            if not why and not want.sized:  # (a declaration's: with no free row too)
                why = i.eliminates(replace(want, free=()))
            if not why:
                break
        if why:
            if generated_only:
                names = ", ".join(f.label or "unnamed" for f in want.nodes[0].factors)
                return f"cannot eliminate {want.field} for {names} — {why}"
            return f"its elimination of {want.field!r}: {why}"
    schedule = Schedule() if schedule is None else schedule
    plan = _offered()  # (its runs with those it brings, as its cover has them)
    brought = [o for i in mine for c, n in i.brings for o in plan if _is(o, c, n)]
    if why := unserved(schedule, [*mine, *brought], arch):
        return why
    storage = schedule.storage.reduced or System.DENSE
    own = [i for i in _offered() if not i.on_request]
    for i in mine:
        held = [o for o in (i, *own) if o.covers == i.covers and stored(o, storage)]
        if reader(i, "Storage.reduced") and not held:
            return f"Storage.reduced={storage.value!r}: no run of {_run(i)} holds it"
    return None


def _runs(kinds, mine, first=None) -> bool:
    """Whether `kinds` are runs of the covers of `mine` in turn (`first`'s first)."""
    heads = mine if first is None else [first]
    return not kinds or any(
        kinds[: len(i.covers)] == i.covers and _runs(kinds[len(i.covers) :], mine)
        for i in heads
    )


def _is(impl, covers, name) -> bool:
    return set(impl.covers) == set(covers) and name in (impl.name, impl.named)


def select(pb, solver, arch, hints=None, **at) -> Selection:
    _, first = next(proposals(pb, solver, arch, hints, **at))
    return first()


def proposals(
    pb,
    solver,
    arch,
    hints=None,
    *,
    recipe=False,
    env=None,
    cls=None,
    declared_classes=False,
    declared_first=True,
    generated_only=False,
):
    """Yield proposals in selection order. With generated_only, yield a skipped
    class's reason in place of its offer and stop before the site defaults."""
    hints = Hints() if hints is None else hints
    known(hints)  # (before anything else reads the problem, as `select`)
    cls = class_key(pb, solver) if cls is None else cls
    asks = recipe or declared_classes or sparse_request(hints)
    uses = declared(arch) if asks and not hints.use else ()
    uses = [u for u in uses if u[0][1].partition("@")[0] not in hints.forbid]
    imported()
    at, said, fell = (hints, cls, arch), (), ()

    @cache
    def problem(placed=None):
        """(its eliminations, the schedule, the logical plan it lowers, as
        `tiers.Class` runs it first; `placed`: a placement proposed)."""
        plan = hints.schedule if placed is None else placed
        logical, sizes = lower(pb, plan, solver), env
        if sizes is None and not declared_classes:
            from ...ir import check_input_data
            from .extent import Env

            sizes = Env(check_input_data(pb))
        return eliminations(logical, sizes), plan, logical

    asked = Schedule() if hints.schedule is None else hints.schedule
    plans = asked.placements(pb) if declared_classes and declared_first else (asked,)
    plans = [None if plan == asked else plan for plan in plans]
    matched = False
    # (schedule-major: a placement's classes in their order before the next one's)
    for default in [Default(cls, arch, u, plan) for plan in plans for u in uses]:
        if sparse_request(hints):
            default = replace(default, use=_storage_use(default.use, hints))
        wants, plan, logical = problem(default.plan)  # (before any of it is built)
        if not declared_first and any(not w.sized for w in wants):
            wants = ()  # (an elimination judged with no size read is no class's)
        why = eligible(
            default.use, wants, plan, arch, logical, generated_only=generated_only
        )
        if why is None:  # (refused at its build: the next is tried)
            matched = True
            yield default, partial(_select, *at, default, said)
            if not declared_first:
                break
        elif generated_only:
            yield default, why
        else:
            said += (f"{default.source}: does not apply, {why}",)
            fell += said[-1:]

    def bundles():
        """A bundle an implementation declares off the plan that runs, admitted as
        those above, beside a hint that requests nothing the bundle does not name."""
        nonlocal said
        if arch == "cpu":
            return
        wants, plan, logical = problem()
        for impl in () if logical.graph is None else _offered():
            if impl.declaration is None or impl.name in hints.forbid:
                continue
            use = impl.declaration(logical, impl.named)
            if not use or any(n.partition("@")[0] in hints.forbid for _, n in use):
                continue
            if not hints.use.items() <= {(r, n.partition("@")[0]) for r, n in use}:
                said += (f"{impl.named}: the hint requests runs it does not name",)
                continue
            default = Default(cls, arch, use)
            lost = sorted(set(use) - {(_run(i), i.named) for i in _offered()})
            why = f"{lost} not registered" if lost else None
            why = why or eligible(
                use, wants, plan, arch, logical, generated_only=generated_only
            )
            if why is None:
                yield default, partial(_select, *at, default, said)
            elif generated_only:
                yield default, why
            else:
                said += (f"{default.source}: does not apply, {why}",)

    # A bare sparse request needs a generated assembly. A generic fallback
    # would mask the matching class's refusal (including a missing cuDSS).
    if matched and sparse_request(hints) and not hints.use and not generated_only:
        return

    # (a class's, unhinted: before the selection without a default, torch the general
    # fallback; else after it, serving only where it is refused at its build)
    first = declared_classes and declared_first and not hints.use
    yield from bundles() if first else ()
    if hints.use or not generated_only:
        yield None, partial(_select, *at, None, said, fell="; ".join(fell))
    if generated_only:
        return
    yield from () if first else bundles()
    yield REQUESTS, partial(_select, *at, None, said, False)


#: the last proposal (`proposals`): the selection without a default of the hint's
#: requests alone, nothing their implementations bring (`Implementation.brings`)
REQUESTS = "the hint's requests alone"


def _select(hints, cls, arch, default, said, brought=True, fell=None) -> Selection:
    """The selection with `default` (None: none); `brought` False: of `REQUESTS`;
    `fell`: why the declared classes before it were not taken."""
    if sparse_request(hints) and default is None and fell and not hints.use:
        _refuse(
            "Storage.reduced",
            "block_csr",
            fell,
            "drop the run pins or use Storage(reduced='dense')",
        )
    prefer = {}
    if default is None:
        source = f"default: none declared for class {cls[:8]} on {arch}"
        if sparse_request(hints):
            source = "hint Storage.reduced='block_csr'"
        use = _storage_use((), hints)
    else:
        source, use = default.source, default.use
    prefer |= {r: (u, source, False) for r, u in use}
    prefer |= {r: (u, f"hint use={u}", True) for r, u in dict(hints.use).items()}
    # A selected implementation offers its companions after the caller's words.
    # A single-node choice also takes precedence over a brought fused run.
    mine = [i for i in _offered() if i.assign is None or requested(prefer, i)]
    explicit = dict(prefer)
    for impl in mine if brought else ():
        run = "+".join(k.__name__ for k in impl.covers)
        want = explicit.get(run, ())
        if want[:1] not in ((impl.name,), (impl.named,)):
            continue
        if impl.name in hints.forbid:
            continue
        for covers, name in impl.brings:
            kinds = {k.__name__ for k in covers}
            if name in hints.forbid or any(kinds & set(r.split("+")) for r in prefer):
                continue
            run = "+".join(k.__name__ for k in covers)
            prefer[run] = (name, f"brought by {impl.named}", False)
    asked = {used.partition("@")[0] for used, *_ in prefer.values()}
    held = [i for i in mine if i.on_request and i.name not in asked]
    said += tuple(sorted({f"{i.named}: offered on request only" for i in held}))
    if not brought:  # (the requests alone: a class offered on the runs named for it)
        named = {(r, u.partition("@")[0]) for r, (u, *_) in prefer.items()}
        on = [("+".join(k.__name__ for k in i.covers), i) for i in mine if i.on_request]
        held += [i for run, i in on if (run, i.name) not in named]
    parts = {
        used.partition("@")[0]
        for run, (used, _, _) in explicit.items()
        if FUSED.intersection(run.split("+"))
    }
    whole = {i.physical for i in mine if {k.__name__ for k in i.covers} == FUSED}
    apart = (i for i in mine if i.on_request and i.physical in whole)
    apart = (i for i in apart if i.name not in parts)  # (a request's parts its own)
    held += [i for i in apart if {k.__name__ for k in i.covers} < FUSED]
    for i in (i for i in mine if i.on_request == "run" and i not in held):
        want = prefer.get("+".join(k.__name__ for k in i.covers), ())
        held += [i] * (want[:1] not in ((i.name,), (i.named,)))
    candidates = tuple(
        i for i in mine if i.name not in set(hints.forbid) and i not in held
    )
    forbid = frozenset(hints.forbid)
    return Selection(source, candidates, MappingProxyType(prefer), said, forbid=forbid)


def covered(selection: Selection, covers) -> None:
    ran = {
        (x.name, name)
        for c in covers
        for on in c
        for x in c[on]
        for name in (x.implementation.name, x.via)
    }
    for run, (impl, source, strict) in selection.prefer.items():
        if strict and (run, impl) not in ran:
            why = f"the plan has no run {run} that {impl} covers"
            _refuse(impl, source, why, "drop the hint, or name a run of the plan")


def unread(selection: Selection, refused: Refused) -> Refused:
    """`refused`, a plan's refusal before its cover reads `selection`, naming the
    requests it then refuses (a hint's: `prefer`'s strict entries)."""
    asked = [f"{run}={u}" for run, (u, _, strict) in selection.prefer.items() if strict]
    if not asked:
        return refused
    why, change = "refused with the plan, before any run is covered", "see above"
    more = Refusal("not_built", "Hints.use", ", ".join(asked), why, change)
    return Refused([*refused.refusals, more])


def lines(covers) -> list:
    return [
        f"  phase {k}  {on.value:<9}  {x.name:<28}  {x.implementation.named:<8}  "
        f"[{x.source}]"
        for k, c in enumerate(covers)
        for on in c
        for x in c[on]
    ]


__all__ = [
    "REQUESTS",
    "Hints",
    "Selection",
    "class_key",
    "covered",
    "imported",
    "lines",
    "proposals",
    "select",
    "statistics",
    "unread",
]
