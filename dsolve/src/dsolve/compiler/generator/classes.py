# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The generated dense classes on the plan site: a class is the implementation of
the runs it covers, named by its shape class, versioned by its reference texts, card
rows and revision (`cards.version`), and offered only where a hint's `use` or a record
row names it (`on_request`). Each brings the reduced solve policy on Factorize+Solve
unless the caller chooses that run (`Implementation.brings`). Its record of choices
is the class's recorded defaults under the choices it is registered with
(`cards.recorded`). The default starts from the record its card rows were measured on
(`cards.measured`) and uses fp64 for the Stop arithmetic.

    COVERS      the runs a class covers, tried in this order: an elimination, its
                products and its assembly as one run (the assembly reads the sums the
                fold and the walk hold in the class's own buffers), the first two
                and the assembly as runs apart (where a factor that eliminates
                nothing is linearized between them: the assembly adds its direct
                blocks to the same sums, `launch.assemble`. The two are tried only
                where a hint or a record row names the class on Linearize, Products
                or Assemble, `plan.select.FUSED`), then each other stage alone
    UNORDERED   the covers whose programs share sums through float atomics (the fold's,
                the walk's and the merges' sums, the merit's cost): their sums run in
                the hardware's order (`Implementation.ordered` False), so an ordered
                execution refuses them by name (`plan.cover`). The others share none
    accepts(nodes) -> None, or why the class does not run `nodes`
    implementations(shape, choices=None) -> the class's, one a cover
    covering(name, record, version) -> the covers' under any record (a class's, or
                a test's record of no class), `covers` and `unordered` its own
    register_class(shape, choices=None)
                the class's, registered (`dense1`, `dense1p` and `ragged1`
                are, at import)
    HONOURS     the storage options an elimination's cover serves
                (`Implementation.honours`): the workspace bytes (its windows,
                `windowed`) and the reduced system's storage (`destination`). A class
                that does not serve one refuses it by name at its admission

A run's admission and prepare share one structural prepare a phase (`setup.Setup`,
kept in the evaluators' context), made by the first run of the phase admitted: its
record settled on the device's architecture (`policy.Policy`). The admission
(`Implementation.admit`, every run of the plan before any is prepared) settles the
run's nodes and makes every refusal of the class (`Setup.admit`), and returns the
buffers its launch keeps apart (`launch.declared`). Once every run of the plan is
admitted, a hint no run of the class reads is refused (`Implementation.admitted`,
`Setup.unread`). The prepare compiles every kernel through the engine's cache the plan
site hands it (`PlanStages`; refused by name without one), adds the run's nodes
(`Setup.prepare`), then makes its launch (`launch.Work`).
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass, replace

from dsolve.compiler.kernel.backend import cuda_arch
from dsolve.compiler.kernel.cache import canon, key
from dsolve.compiler.registry import (
    Implementation,
    precision,
    register,
    registered,
)
from dsolve.compiler.plan import nodes as N
from dsolve.compiler.plan.cut import Boundary
from dsolve.compiler.products import made
from dsolve.errors import Refusal, Refused

from . import applicable as A
from dsolve.compiler.generator import card_rows, cards, destination, phase, camera_factors as retained, row_query, windowed
from .choices import POINTS_F32, Choices, declared
from .compiled import Kernels
from .launch import Work
from .policy import Policy
from .setup import Setup, roles, stored_dtype

COVERS = (
    (N.Linearize, N.Products, N.Assemble),
    (N.Linearize, N.Products),
    (N.Assemble,),
    (N.Refresh,),
    (N.Damp,),
    (N.Stop,),
    (N.Retract,),
    (N.Backsub,),
    (N.Evaluate,),
    (N.Sample,),
)
UNORDERED = (*COVERS[:3], (N.Evaluate,))
#: the linearization of a factor without a pivot, its rows added to the phase's system
#: (`retained`): a class of class products runs it beside its own elimination. (The
#: stored route's is registered by its name, `retained.NAME`)
ROWS = (N.Linearize,)
#: the covers that run a node of a row-form stage (`Implementation.stages`): the fold
#: and the Sample wherever offered, a stage's Stop, Retract and Backsub where a request
#: names the class on their run ("run", `plan.cover.requested`: a hint's `use`, never a
#: record row or a companion; a hint naming the fold alone keeps them on torch); those
#: offered on their run alone (`Implementation.on_request` "run": the projected Sample)
STAGED = dict.fromkeys((*COVERS[:3], (N.Sample,)), True)
STAGED |= dict.fromkeys(((N.Stop,), (N.Retract,), (N.Backsub,)), "run")
NAMED = ((N.Sample,),)
HONOURS = {
    "Storage.workspace_bytes": windowed.chosen,  # (a record its choice parts pass)
    "Storage.reduced": destination.chosen,
}


def meets(part, record) -> bool:
    """Whether `record` passes an admission's choice part `part` (which refuses)."""
    try:
        return part(record) is None
    except Refused:
        return False


def accepts(nodes):
    """None where the class runs `nodes`, else why not (the selection then tries the
    next implementation)."""
    lin = nodes[0] if isinstance(nodes[0], N.Linearize) else None
    if lin is not None and len(nodes) == 1:
        return None if lin.eliminate is None else "a pivot needs its products"
    for n in nodes:
        if isinstance(n, N.Linearize) and n.eliminate is None:
            return "no eliminated field"
        if isinstance(n, N.Products) and n.pivots is not lin.pivots:
            return "another elimination's pivots"
        # (apart: the products of the eliminations whose sums its admission names:
        # one, or several on the stored route, `Setup.index`)
        if lin is not None and isinstance(n, N.Assemble):
            direct = {b for b in lin.direct if b is not None}
            one = len(n.products) == 1 and tuple(n.products[0]) == tuple(nodes[1].out)
            if not one or direct != set(n.direct):
                return "an assembly of more than one elimination's products"
        if isinstance(n, N.Backsub) and (not n.rows or n.step is None):
            return "no cross rows or reduced step"
        if isinstance(n, N.Refresh) and isinstance(n.out.buffer.port, Boundary):
            return "a derived field's boundary"
    return None


def _flat(nodes):
    for n in nodes:
        if isinstance(n, N.Menu):
            yield from (m for alt in n.alternatives for m in _flat(alt))
        else:
            yield n


def _phase(plan, node) -> int:
    """The phase whose region holds `node` (a menu's alternatives searched, and the
    region's search)."""
    for k, region in enumerate(plan.graph.regions):
        every = (*region.at.values(), region.entry, region.search)
        if any(n is node for ns in every for n in _flat(ns)):
            return k
    why = "a phase's entry is not built on the generated classes"
    _not_built(type(node).__name__, why, "run its entry on the torch stages")


def _not_built(asked, why, change):
    raise Refused(
        [Refusal("not_built", "the generated dense class", asked, why, change)]
    )


def _setup(choices, named, nodes, plan, env, buffers, *, size=False, roles=None):
    """The phase's structural prepare, made once (its kernels at the first prepare).
    `roles`: the class's role templates (`Choices.typed`)."""
    k = _phase(plan, nodes[0])

    def make(reg=buffers, ctx=env, kernels=None):
        arch = "cpu" if env.device.type == "cpu" else cuda_arch(env.device)
        resolved = env.once((named, k), lambda: destination.choose(buffers, choices))
        policy = Policy(resolved, arch)
        if plan.schedule.execution.capture == "require_graph":
            choice = "launch.device_scalars"
            if choice in resolved.hints and not resolved.get(choice):
                _not_built(
                    "Execution.capture='require_graph'",
                    f"{named} explicitly requests {choice}=False",
                    "drop the host scalar hint or choose best-effort capture",
                )
            policy.resolve({choice: True}, "Execution.capture='require_graph'")
        if resolved is not choices:
            policy.notes["solve.destination"] = "the plan's Storage.reduced"
        at = plan.graph.regions[k].at.values()
        lin = [n for ns in at for n in _flat(ns) if isinstance(n, N.Linearize)]
        lin = [n for n in lin if n.eliminate is not None]
        if lin:
            policy.phase(max(ctx.size(n.eliminate.space) for n in lin))
        asm = [n for ns in at for n in _flat(ns) if isinstance(n, N.Assemble)]
        budget = plan.schedule.storage.workspace_bytes
        work = (
            ctx.once((named, "phase work"), dict)
            if len(plan.graph.regions) > 1
            else None
        )
        args = (policy, kernels, reg, ctx, (), f"{named}#{k}", lin, budget, asm)
        return made("mixed setup", Setup, *args, work, roles)

    setup_key = named, "setup", k

    def dry_launch(reg, host, off):
        def predict():
            # A failed allocation clears the memo. Keep no setup alive for a
            # later size query, which can admit its own runs after that failure.
            dry = make(reg, host, off)
            source = env.memo.get(setup_key)
            return dry if source is None else dry.reuse_admission(source)

        dry = host.once((named, k), predict)
        made("mixed stages", dry.prepare, nodes)
        return Work(dry, nodes, plan.graph.loop)

    setup = env.once(setup_key, make)
    if size and env.size_runs is not None:
        env.size_runs[nodes] = dry_launch
    return setup


def _admit(choices, named, templates):
    def admit(nodes, *, plan, env, buffers):
        at = dict(size=True, roles=templates)
        setup = _setup(choices, named, nodes, plan, env, buffers, **at)
        return setup.admit(nodes)

    return admit


def _admitted(named):
    def admitted(nodes, *, plan, env, buffers):
        env.memo[named, "setup", _phase(plan, nodes[0])].unread(nodes)

    return admitted


class Prepare:
    """A class's prepare: its run's `Work`, which calls the class's own stages alone
    (the plan site checks every other's calls, one wrapping this prepare's included)."""

    def __init__(self, choices, named, templates=None):
        self.choices, self.named, self.templates = choices, named, templates

    def minimum(self, nodes, step, env, arch, sparse, goal):
        """A lower bound for an unwindowed elimination. Only a separate class
        cross buffer guarantees at least four bytes per live column. Omit all
        padding and count one phase alone, even if the phases cannot share."""
        if not isinstance(nodes[0], N.Linearize) or nodes[0].eliminate is None:
            return 0
        lin = [n for n in step if isinstance(n, N.Linearize) and n.eliminate]
        asm = [n for n in step if isinstance(n, N.Assemble)]
        if (
            len(lin) != 1
            or len(asm) != 1
            or len(nodes) < 2
            or not isinstance(nodes[1], N.Products)
            or tuple(nodes[1].out) not in map(tuple, asm[0].products)
        ):
            return 0
        policy = Policy(destination.target(self.choices, sparse), arch)
        policy.phase(env.size(lin[0].eliminate.space))
        opt = policy.choices
        if opt.schur.products != "class" or opt.schur.compose:
            return 0
        lay = env.layout(nodes[1].out[0].port.batch)
        size = 4 * lay.cross_entries(asm[0].system.port.columns)
        typed = opt.typed(roles(lin[0]), self.templates)
        return windowed.minimum(
            typed, lay, lin[0], size, stored_dtype(typed, "E"), goal if sparse else None
        )

    def __call__(self, nodes, *, plan, env, buffers, cache):
        if cache is None:
            why = "a generated class compiles through the engine's compile cache"
            _not_built("cache=None", why, "hand the plan site its cache (PlanStages)")
        setup = _setup(
            self.choices, self.named, nodes, plan, env, buffers, roles=self.templates
        )
        if setup.kernels is None:  # (`Kernels` has a length: no truth test)
            setup.kernels = Kernels(setup.choices, cache, env.menu, env.loss_args)
        made("mixed stages", setup.prepare, nodes)
        env.memo[HANDED] = env.once(HANDED, int) + 1  # (`PlanStages._prepare` reads it)
        return Work(setup, nodes, plan.graph.loop)


#: the site memo's count of the class setups handed out (`Prepare`, its one door)
HANDED = "handed setups"


def stock(shape: str):
    """The shape's recorded choices, including the loop's fp64 Stop arithmetic."""
    choices = cards.measured(shape)
    operations = tuple(
        (name, replace(op, arithmetic="f64") if name.startswith("stop_") else op)
        for name, op in choices.operations
    )
    return cards.recorded(replace(choices, operations=operations), shape)


def linearize_templates(record):
    """The role templates of a record whose products are "class" (`Choices.typed`):
    its measured linearize:0 and :1. A class registered with them types each
    factor's fold by its role, where its record does not say otherwise."""
    if record.schur.products == "class":
        return tuple(record.operation(f"linearize:{role}") for role in (0, 1))


def implementations(shape: str, choices=None) -> tuple:
    """The class `shape`'s implementations, one a cover (module docstring)."""
    base = stock(shape)
    record = base if choices is None else cards.recorded(choices, shape)
    version = cards.version(shape, card_rows.TEXTS[shape])
    own, offer = (), None
    if base.schur.products == "class":
        own, offer = ((*COVERS, ROWS),), retained.own
    at = dict(base=base, offer=offer, templates=linearize_templates(base))
    return covering(shape, record, version, *own, **at)


def _differences(value, base, name):
    if canon(value) == canon(base):
        return
    if is_dataclass(value) and type(value) is type(base):
        for f in fields(value):
            yield from _differences(
                getattr(value, f.name), getattr(base, f.name), f"{name}.{f.name}"
            )
    elif name == "operations" and [n for n, _ in value] == [n for n, _ in base]:
        for (n, op), (_, old) in zip(value, base, strict=True):
            yield from _differences(op, old, f"operations[{n}]")
    else:
        yield name, value


def _registration(version, record, base):
    """The registered version and the choices to disclose beside it."""
    choices = {n: record.get(n) for n in sorted(record.hints)}
    if record is base or (base is not None and canon(record) == canon(base)):
        return version, choices
    if base is not None:
        for f in fields(record):
            if f.name != "hints":
                choices.update(
                    _differences(getattr(record, f.name), getattr(base, f.name), f.name)
                )
    return key(version, record), choices


def covering(
    name,
    record,
    version,
    covers=COVERS,
    unordered=UNORDERED,
    *,
    base=None,
    parts=False,
    offer=None,
    templates=None,
) -> tuple:
    """The implementations of `covers` under `record`. `offer` (plan, named): the
    bundle the class declares off a plan with rows that keep no pivot (`retained`).
    `templates`: the folds it types each factor's by its role (`Choices.typed`)."""
    version, choices = _registration(version, record, base)
    if templates != (None if base is None else linearize_templates(base)):
        # (the role templates it types each factor's fold by are part of what it is:
        # the stock declaration's are its base's)
        version = key(version, "role templates", templates)
        choices["role templates"] = templates and tuple(
            (t.arithmetic, t.dot, t.shared) for t in templates
        )
    if parts:
        version = key(version, "phase contributions")
    description = ", ".join(f"{n}={v!r}" for n, v in choices.items())
    for n, _, decides, accuracy, _ in declared():
        if n in choices and accuracy == "precision" and choices[n] is not False:
            description += ". " + decides
    named = f"{name}@{version}"

    def runs(nodes):
        # (each fold as the role templates type it, `Choices.typed`: a template may
        # round the fold of a factor the record itself does not name)
        typed = [
            record.typed(roles(n), templates)
            for n in nodes
            if isinstance(n, N.Linearize) and n.eliminate is not None
        ]
        rounds = any(r.rounds_data for r in (record, *typed))
        return accepts(nodes) or A.data_rounded(rounds, factors(nodes))

    def eliminates(want, chosen=record):
        # (its shape class's test of the elimination, as its admission asks it: a
        # stored route's products read neither the factors nor the shared rows)
        mode, stored = record.schur.products, record.schur.products == "destination"
        at = (0, ()) if stored else (want.factors, want.free)
        shape = record.launch.shape
        if shape and (
            why := A.shape_class(
                shape, mode, want.width, record.form, *at, sized=want.sized
            )
        ):
            return why
        if chosen.backsub.owner:
            lin = want.nodes[0]
            typed = chosen.typed(roles(lin), templates)
            return A.owner_precision(
                (typed.operation(f"linearize:{k}") for k in range(want.factors)),
                lin.factors,
            )

    def contribution(want, env, *, general=False):
        from dsolve.compiler.plan.trace import observation_pairs

        lin = want.nodes[0]
        # Preserve each producer's physical family under an assembly-only hint.
        # Keyed member rows use class products; independent incidence uses stored
        # products. The alias must not rank these by registration order.
        if not general and (
            (record.schur.products == "destination") == member_join(lin)
        ):
            return None
        pairs = observation_pairs(lin) if record.schur.products == "class" else ()
        adjusted = replace(want, factors=want.factors - len(pairs))
        if runs(want.nodes):
            return None
        chosen = _folded(record) if pairs else record
        if eliminates(adjusted, chosen):
            return None
        if not pairs:
            return result
        return covering(
            name,
            chosen,
            version,
            covers,
            unordered,
            base=base,
            parts=True,
            templates=templates,
        )

    served = tuple((a, None) for a, part in HONOURS.items() if meets(part, record))

    def companion(kinds):
        return next((i for i in result if i.covers == kinds), None)

    result = tuple(
        Implementation(
            name,
            cover,
            accepts=runs,
            prepare=Prepare(record, named, templates),
            state=named,  # (the key its setup is made once under)
            admit=_admit(record, named, templates),
            # (it keeps no buffer beyond the declared specs: main's output map, the
            # one that owned two squares, is cut, so its admission needs no dry launch)
            allocated=lambda nodes: (),
            admitted=_admitted(named),
            ordered=False if cover in unordered else None,
            stages=cover in STAGED and STAGED[cover],  # (`local`, `launch.staged`)
            version=version,
            registration_choices=description,
            about=f"generated kernels, {precision(record.operations)}",
            on_request="run" if cover in NAMED else True,
            # (a Sample named alone leaves the linear solve where it is)
            brings=()
            if cover in NAMED
            else (((N.Factorize, N.Solve), "linear_solve"),),
            honours=served + (("Execution.capture", ("require_graph",)),)
            if N.Linearize in cover
            else tuple(s for s in served if s[0] == "Storage.reduced")
            if N.Assemble in cover
            else (),
            statistics=Work.statistics
            if N.Linearize in cover and cover != ROWS
            else None,
            rows=row_query.rows if N.Evaluate in cover else None,
            eliminates=eliminates if N.Linearize in cover and cover != ROWS else None,
            product_ranks=(2, 1, 1, 1)
            if cover == ROWS or {N.Products, N.Assemble} & set(cover)
            else (),
            declaration=offer if cover == (N.Assemble,) else None,
            contribution=contribution if cover == (N.Linearize, N.Products) else None,
            companion=companion,
        )
        for cover in covers
    )
    return result


def register_class(shape: str, choices=None) -> None:
    for impl in implementations(shape, choices):
        register(impl)


def factors(nodes) -> tuple:
    """The factors whose data `nodes` read: their linearizations' and merits'."""
    kinds = (N.Linearize, N.Evaluate)
    return tuple(f for n in nodes if isinstance(n, kinds) for f in n.factors)


def member_join(node):
    """Whether an eliminated row is a member of a keyed observation join."""
    from dsolve.ir import Join

    for gathers in node.gathers:
        for g in gathers:
            if (
                not isinstance(g.buffer.port, N.Values)
                or g.buffer.port.field is not node.eliminate
                or not g.path.maps
            ):
                continue
            projection = g.path.maps[-1]
            join = projection.domain
            if not isinstance(join, Join) or not join.on:
                continue
            other = join.left if projection is join.right else join.right
            if projection in (join.left, join.right) and any(
                other in r.path.maps
                and isinstance(r.buffer.port, N.Values)
                and r.path.end in {left.end for left, _ in join.on}
                for r in gathers
            ):
                return True
    return False


def _folded(base):
    record = base.having(
        {"fold.pair_last": True, "tables.preserve_keys": False}, hint=True
    ).having(
        {
            "fold.residual_dot": True,
            "fold.cross_first": True,
            "schur.rows": 32,
            "schur.row_pad": 32,
            "schur.ranges": 8,
            "schur.tile": 16,
        }
    )
    ops = dict(record.operations)
    for name, op in ops.items():
        if name == "schur" or name.startswith("linearize:") and op.class_local:
            ops[name] = replace(op, shared="f64", scope="global")
    return replace(record, operations=tuple(ops.items()))


register(
    Implementation(
        "holistic",
        (N.Assemble,),
        about="the camera system assembled from the phase's contributions",
        on_request="run",
        assign=phase.assign,
        brings=(((N.Factorize, N.Solve), "linear_solve"),),
    )
)


register_class("dense1")
register_class("dense1p")
register_class("ragged1")

from dsolve.compiler.generator import depth_only as _points

_points_implementations = (
    _points.implementations()
    + _points.implementations(Choices(), name="points1_f64", default=False)
    + _points.implementations(POINTS_F32, name="points1_f32", default=False)
)
for _impl in _points_implementations:
    register(_impl)

_eliminating = next(
    i.named
    for i in registered(requested=True)
    if i.name == "ragged1" and i.covers == (N.Linearize, N.Products)
)
for _impl in retained.implementations(
    stock("ragged1"), covering, retained.NAME, _eliminating
):
    register(_impl)

GENERATED = frozenset((*card_rows.TEXTS, _points.NAME, retained.NAME))
#: the generator's own prepares by exact type, each a class's one door: the plan site
#: checks the calls of every other (`PlanStages._prepare`), a subclass's included
DOORS = frozenset({Prepare, *(type(i.prepare) for i in _points_implementations)})

__all__ = [
    "COVERS",
    "DOORS",
    "GENERATED",
    "HONOURS",
    "NAMED",
    "STAGED",
    "UNORDERED",
]
__all__ += ["Prepare", "accepts"]
__all__ += ["covering"]
__all__ += ["implementations", "stock"]
__all__ += ["register_class"]
