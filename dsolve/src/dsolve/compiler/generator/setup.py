# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The structural prepare of the generated dense classes: every table, proof and kernel
of a plan's eliminations and of the stages beside them, made once from the plan's nodes
and the checked inputs, before the plan site allocates or loads anything.

    Setup(policy, kernels, buffers, env, nodes, owner, eliminations=(), budget=None,
          asms=())
        `policy` the settled record (`policy.Policy`), `kernels` the compile site
        (`compiled.Kernels`), `buffers` the plan site's registry
        (`plan.buffers.Buffers`: the plan's buffers' sizes in `specs`, and the maker of
        every buffer and table of the generator, named under `owner`), `env` the
        evaluators' context (`plan.torch.ExecutionContext`), `nodes` covered nodes
        known before the first run (the plan site's: none), `eliminations` the
        phase's (its Linearize nodes): the one a stage of the class alone runs over,
        `budget` the schedule's workspace bytes: an elimination's rows are then
        walked a window at a time (`windowed`, `plan.windows`), `asms` the
        phase's assemblies: an elimination's run apart finds its own among them.
        `kernels` None until the first prepare: an admission compiles nothing
        admit(nodes) -> the buffers the run's launch keeps apart (`launch.declared`)
                the structural part, once a node, kept in `admitted`: `nodes`
                indexed (`index`), each elimination's record settled on the plan's
                facts and its windows planned (`structure`: entered in the registry
                at its prepare), then each other stage's refusals (`check`).
                Every refusal of the class is made here, and nothing is registered
                or compiled: a refusal that reads the hints, the record, the
                architecture or the plan's structure comes before any run of the
                plan is prepared (`Implementation.admit`). The admissions come in
                the cover's order, which puts each elimination before the stages
                that read what it builds (its Backsub and Evaluate): one met first
                is refused by name (`check`, `structure`)
        prepare(nodes) -> {node: its setup}
                a run's `nodes` admitted, the eliminations first (the other stages
                read their owner tables), then each other node; every setup made
                kept in `made`. A setup holds host facts, registered tables and
                buffers and its compiled kernels: no tensor is made from an input's
                values here (a member-major copy is a buffer its launch writes,
                `major` from its source by `repack`)

What runs where: the products of a class (`schur.products` "class") here, the stored
route (`schur.products` "destination") in the module `ragged`, with the per-factor
merit of `factor_costs`. The other stored forms, and the general back-substitution and
merit on the products of a class, are refused by name.
"""

from __future__ import annotations

import math
from copy import copy
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np

from dsolve.ir.nodes import NATIVE_TYPES, computed, native
from dsolve import expr as ex
from dsolve.compiler.kernel.backend import get_backend, multiprocessors
from dsolve.compiler.load_placement import candidate_sets, preserves_resources
from dsolve.compiler.plan import nodes as N
from dsolve.compiler.plan.buffers import fits32
from dsolve.compiler.plan.buffers import Held, Lifetime, Residency, check_sizes, freeze
from dsolve.compiler.plan.relation import admit
from dsolve.compiler.plan.trace import traced
from dsolve.compiler.plan.windows import plan as windows_plan
from dsolve.compiler.plan.windows import Window, Windows, whole
from dsolve.compiler.products import made
from dsolve.errors import Refusal, Refused
from dsolve.ir import segments, types

from . import applicable as A
from . import cards
from . import destination as D
from dsolve.compiler.generator import merit as G
from . import kernels as K
from . import local as L
from dsolve.compiler.generator import general as ragged
from . import regular
from . import windowed
from .choices import RECORDS, refuse
from .members import building, declared, fact
from .class_sums import merge_ir, scoped, single
from dsolve.compiler.kernel import ir as kir
from .compiled import options
from .elimination import factor_rows, pivot_kernel
from .owned import Owner, address_forms
from .owned import complete_cross, cross_additions, major, meets, reads, repacks, table
from .schur import (
    RECOVER_REFUSED,
    ObservationProducts,
    checked_live_rows,
    checked_row_support,
    row_blocks,
    sparse_row_support,
    PointOwner,
    class_operands,
    column_tiled,
    point_addresses,
    schur_class,
)
from . import stages as gen_stages
from .stages import damp_ir, memo_ir, refresh_ir
from .tables import Members, SetClasses, columns, distinct, edge_classes, key_classes
from .tables import padded, proved

#: the kernels that read a table or buffer, by what it is
FOLD, WALK, MERGE = ("linearize",), ("class schur",), ("class merge",)
BACK, MERIT, HOST = ("owned backsub",), ("owned merit",), G.HOST
OWNER = FOLD + BACK + MERIT
#: per pivot buffer, (its readers, its writers)
PIVOT = {"Own": (("inverse", *BACK), FOLD), "P": (WALK + BACK, ("inverse",))}
PIVOT |= {"Inv": (WALK, ("inverse",)), "E": (("inverse", *WALK), FOLD)}


def general(choices, name, what, why):
    """Refuse the general value of `name`, which the class does not build (`why`): by
    the hint that turned off `what` through the needs in between when one did."""
    hinted = A.turned_off(choices, name)
    if hinted is None:
        refuse(name, choices.get(name), why, "set it")
    said = f"it turns off {what} ({name}), which the generated classes need: {why}"
    refuse(hinted, choices.get(hinted), said, "drop the hint")


def label(f):
    """A field's label as a buffer name's part ("x": an unlabelled field)."""
    return (f.label or "x").replace(" ", "_")


def roles(node) -> dict:
    """{k: the measured fold its factor k is typed as} (`Choices.typed`)."""
    return {
        k: int(f.space is node.eliminate.space or direct is None)
        for k, (f, direct) in enumerate(zip(node.factors, node.direct, strict=True))
    }


def _kind(node) -> str:
    """A covered node's stage kind (`A.READ_BY`)."""
    return type(node).__name__.lower()


def stored_dtype(opt, port) -> str:
    """The dtype the elimination's buffer `port` is stored in under the record `opt`."""
    typed = opt.storage.typed and opt.operation("pivot").dtype(port) == "f32"
    f32 = typed or (opt.partial_dtype == "f32" and port in ("Own", "E"))
    return "float32" if f32 else "float64"


def placed_ranges(owner, places, prior, pad, card):
    """Bucket whole source ranges by admitted view count and live column extent:
    (placement, width, bounds), the [first, stop) tiles of each source of the bucket.
    `card(views)`: the placement of a bucket of that view count (`Setup.placement`)."""
    tiles = owner["tile"][:, 0]
    edges = np.r_[0, np.flatnonzero(tiles[:-1] != tiles[1:]) + 1, len(tiles)]
    if not len(tiles):
        refuse("Gluon member", "gen_observation_products", "empty point ranges")
    if len(tiles) >= 2**31:
        refuse("Gluon member", "gen_observation_products", "point ranges exceed int32")
    sources = tiles[edges[:-1]]
    counts = owner["members"][sources]
    schedules = {n: card(int(n)) for n in np.unique(counts)}
    keys = np.where(
        np.isin(counts, [n for n, p in schedules.items() if p.dot]), counts, 0
    )
    if not owner["affine"]:
        keys = np.zeros_like(counts)
    last_col = places.max(1)
    for key in np.unique(keys):
        keep = keys == key
        active = sources[keep]
        sig = owner["signatures"][active]
        maximum = np.where(sig >= 0, last_col[sig], -1).max()
        if prior is not None:
            maximum = max(maximum, prior[active, 0].max())
        width = min(pad, max(16, (int(maximum) + 16) // 16 * 16))
        placement = card(int(key))
        if key:
            placement = replace(placement, extent=int(key))
        yield placement, width, np.stack((edges[:-1][keep], edges[1:][keep]), -1)


def cut_ranges(bounds, grid):
    """Each source's [first, stop) tiles of `bounds` cut into the `grid.parts`
    consecutive near-equal ranges of its CTAs: (sources, parts, 2)."""
    if reasons := grid.check(0):
        refuse("Gluon member", "gen_observation_products", ", ".join(reasons))
    first, stop = bounds[:, :1], bounds[:, 1:]
    cuts = first + (stop - first) * np.arange(grid.parts + 1) // grid.parts
    return np.stack((cuts[:, :-1], cuts[:, 1:]), -1)


def _live_tiles(col, width, tiles, at):
    """Upper tile pairs in grid order, with row tiles relative to each window."""
    n = col.shape[1] // width
    used = (col.reshape(len(col), n, width) >= 0).any(2)
    has = used[tiles[:, 0]] & (tiles[:, 2] > 0)[:, None]
    up = np.arange(n)[None, :] <= np.arange(n)[:, None]
    row, b, a = np.nonzero(has[:, :, None] & has[:, None, :] & up)
    starts = np.searchsorted(row, at)
    row -= at[np.searchsorted(at, row, "right") - 1]
    live = np.stack((row, a, b), 1, dtype=np.int32, casting="unsafe")
    h = used.sum(1)
    return live.ravel(), starts, h * (h + 1) // 2


def _again(mine, change: str, opt, factors: int, count, budget: int):
    """The windows of `mine` under `budget`, refused as `Setup.structure` refuses
    them (`Windows.again`)."""
    windows = windows_plan(mine, budget, change)
    windowed.several(windows, opt, factors)
    if count is not None:
        windowed.recycle(windows, count)
    return windows


class _Again:
    """The tables a run's windows split, their entries under another budget's windows
    (`Windows.again`): what the storage ladder's count reads (`plan_storage.Counts`).
    `walk`: the run's walk tiles before the split, `classes` its classes."""

    def __init__(self, windows, walk, classes: int):
        self.windows, self.walk, self.classes = windows, walk, classes
        self._at = None, None  # (the last windows and their tiles)

    def of(self, entries):
        """A table's `again` (`Setup.table`): None where no other budget plans its
        windows."""
        return None if self.windows.again is None else (self.windows, entries)

    def tiles(self, windows):
        if self._at[0] is not windows:
            self._at = windows, windows.split(self.walk)[0]
        return self._at[1]

    def cells(self, windows) -> int:  # (a window's and a class's, `windowed.layout`)
        return len(windows.starts) * self.classes

    def tile(self, windows) -> int:
        return 3 * len(self.tiles(windows))

    def rows(self, windows) -> int:
        return len(self.tiles(windows))

    def live(self, windows) -> int:  # (a tile's live pairs, its class's `pairs`)
        tl = self.tiles(windows)
        return 3 * int(self.pairs[tl[:, 0]][tl[:, 2] > 0].sum())


class _Pieces:
    """The number of tiles an owner fold's split cuts its tiles into under another
    budget's windows (`Windows.pieces`, kept for the last ones): its `Model`'s and
    its share of `cost` (`count`), its `owner.tile`'s entries (`tiles`)."""

    def __init__(self, tiles, rows):
        self.of, self._at = (tiles, rows), (None, None)

    def count(self, windows) -> int:
        if self._at[0] is not windows:
            self._at = windows, windows.pieces(*self.of)
        return self._at[1]

    def tiles(self, windows) -> int:
        return 3 * self.count(windows)


def _cross_bounds(sets, last, pad, name, windows, runs=False, stride=False):
    """Bounds of the stored operands and their addresses under new cuts."""
    eat, en, _ = windowed.layout(windows, sets, last, pad, name)
    if stride:
        return 0, max(en.bounds()[1], windows.entries[name] - 1)
    if runs:
        base, _ = windowed.bases(windows, sets, eat, en)
        return base.min(initial=0), max(eat.bounds()[1], windows.entries[name] - 1)
    return eat.bounds()


def compose_precision(opt, factors):
    """Admit the rounded boundaries a private cross row and forwarded pivot preserve."""
    pivot, walk = opt.operation("pivot"), opt.operation("schur")
    work = pivot.arithmetic

    def matching(name, dtype):
        if dtype != work:
            refuse(
                "schur.compose",
                True,
                f"{name} is {dtype}, pivot arithmetic is {work}",
                f"set {name} to {work} or turn off schur.compose",
            )

    for k in range(factors):
        matching(
            f"linearize:{k} arithmetic", opt.operation(f"linearize:{k}").arithmetic
        )
    matching("Schur arithmetic", walk.arithmetic)
    for port in ("Own", "P", "E"):
        matching(f"{port} storage", stored_dtype(opt, port).replace("float", "f"))
    # The fold accumulator reads its E type from the fold's storage record.
    # A staged walk reads the allocated E/P buffers through its operation record.
    for k in range(factors):
        name = f"linearize:{k}"
        stored = {"E": opt.partial_dtype} | dict(opt.operation(name).storage)
        matching(f"{name} E storage", stored["E"])
        for port in ("Own", "P", "Scale"):
            if port in stored:
                matching(f"{name} {port} storage", stored[port])
    for port in ("E", "P"):
        matching(f"schur {port} storage", walk.dtype(port))
    matching("schur.dot operand type", walk.dot[1])
    if walk.dot == ("tf32x3", "f64"):
        refuse(
            "schur.compose",
            True,
            "tf32x3 contracts fp32 operands",
            'set schur.dot to ("ieee", "f64") or turn off schur.compose',
        )


def live(fns, opt):
    """The argument names the kernels `fns` read (None: every name, without
    `fold.live_reads`): what a launch binds and what `Setup.narrow` registers."""
    names = (fn if isinstance(fn, frozenset) else fn.fn.arg_names for fn in fns)
    return set().union(*names) if opt.fold.live_reads else None


def freeze_tables(value):
    """Protect the admission's host tables without entering the IR or forcing
    lazy tables. Each registry builds its own launch from these same arrays."""
    if isinstance(value, np.ndarray):
        freeze(None, value)
    elif isinstance(value, (SimpleNamespace, Members, Windows, Window)):
        freeze_tables(vars(value))
    elif isinstance(value, (regular.Owners, regular.Places, regular.RunClasses)):
        freeze_tables(vars(value))
    elif isinstance(value, (dict, tuple, list)):
        for part in value.values() if isinstance(value, dict) else value:
            freeze_tables(part)


class Setup:
    def __init__(
        self,
        policy,
        kernels,
        buffers,
        env,
        nodes,
        owner,
        eliminations=(),
        budget=None,
        asms=(),
        phase_work=None,
        templates=None,
    ):
        self.policy, self.kernels, self.buffers = policy, kernels, buffers
        # (`Choices.typed`: the class's role templates, each elimination's record)
        self.measured, self.templates, self.records = policy.choices, templates, {}
        self.env, self.owner, self.eliminations = env, owner, tuple(eliminations)
        fields = dict.fromkeys(n.eliminate for n in self.eliminations)
        self.prefixes = {f: label(f) + "." for f in fields}
        if len(set(self.prefixes.values())) < len(fields):
            self.prefixes = {f: f"{env.pb.nodes.index(f)}.{label(f)}." for f in fields}
        self.budget, self.phase_work = budget, phase_work
        self.assemblies = tuple(asms)  # (the phase's: a run may hold none of its own)
        self.apart = {}  # {node: what it reads of another implementation's elimination}
        self.linearizations, self.products, self.asm, self.made = {}, {}, {}, {}
        self.data, self.at, self.major, self.launched = {}, "", {}, []
        self.fold_facts = {}
        self.owners, self.repack, self.precisions = {}, {}, {}
        self.walk_fields, self.said = set(), None
        self.rows32 = {}  # (a gather's path: its rows in 32 bits, `narrow`)
        self.folds, self.tests = {}, {}
        # (the admission's: each node's, the owners' host tables, the inputs repacked)
        self.admitted, self.hosts, self.majored = {}, {}, set()
        # (each owner fold's tiles cut by its windows: made by the admission's dry
        # launch, read again by the launch, `owner_split`)
        self.owner_splits = {}
        # (what it makes of input values: their writer, the member orders, a released
        # source's inverse ones)
        self.writer, self.perms, self.orders = None, {}, {}
        self.memo = env.proof_memo()  # (host proofs shared by the producers)
        self.pairs, self.pair_nodes, self.partial = {}, {}, {}
        self.index(nodes)
        ragged.admit(self.choices)  # (whatever node kinds the run holds)

    def __capture_children__(self) -> dict:
        """The prepared stages and the tables used to assemble their operands."""
        return dict(
            made=self.made,
            data=self.data,
            rows32=self.rows32,
            owners=self.owners,
            major=self.major,
            repack=self.repack,
            perms=self.perms,
            orders=self.orders,
        )

    def index(self, nodes):
        """`nodes`' eliminations, their products and their assemblies (a run's own or
        the phase's, apart), by the pivots."""
        for n in nodes:
            if isinstance(n, N.Linearize) and n.eliminate is not None:
                self.linearizations[n.pivots] = n
            elif isinstance(n, N.Products):
                self.products[n.pivots] = n
        every = (*self.assemblies, *nodes)
        for node in (n for n in every if isinstance(n, N.Assemble)):
            mine = [
                p
                for p in self.products.values()
                if tuple(p.out) in [tuple(x) for x in node.products]
            ]
            direct = {
                b
                for p in mine
                for b in self.linearizations[p.pivots].direct
                if b is not None and not isinstance(p.out[0].port, N.ReducedProduct)
            }
            # (several eliminations' products: on the stored route, each elimination's
            # system its own, added into the first's at the assembly, `launch.assemble`.
            # Another implementation's: its part, added in alike, `parts`)
            if mine and direct <= set(node.direct):
                for p in mine:
                    self.asm[p.pivots] = node
            elif any(node is n for n in nodes):
                if all(isinstance(p[0].port, N.ReducedProduct) for p in node.products):
                    continue
                if len(node.products) == 1:
                    why = "its assembly adds to the sums the class's own elimination "
                    why += "keeps (Launch.private), which the class runs"
                    change = "cover the elimination with the class too (Hints.use)"
                else:
                    why = "its assembly adds to the sums the class's own "
                    why += "eliminations keep "
                    why += (
                        "(Launch.private): one elimination's, or on the stored route "
                    )
                    why += (
                        "(schur.products = destination) several, each run by the class"
                    )
                    change = "cover every elimination with the class too (Hints.use)"
                asked = f"Assemble of {len(node.products)} products"
                raise Refused([Refusal("not_built", self.owner, asked, why, change)])

    def assembled(self, asm) -> list:
        """The pivots of the eliminations whose products `asm` assembles, in the order
        of its products (the first's system is the plan's, `ragged.eliminate`)."""
        order = [tuple(x) for x in asm.products]
        mine = [p for p, a in self.asm.items() if a is asm]
        return sorted(mine, key=lambda p: order.index(tuple(self.products[p].out)))

    def others(self, asm) -> list:
        """The direct blocks of the assembly `asm` its elimination does not fold: the
        ones another run wrote, of a factor that eliminates nothing. (No mapping's
        pair is among them: an assembly after a mapping takes the mapping's
        products, which `index` links to no elimination. Another implementation's
        elimination folds its own too: they come in its part, `parts`.)"""
        own = [x for lin in self.eliminations for x in lin.direct]
        return [b for b in asm.direct if all(b is not x for x in own)]

    def assembles(self, asm) -> bool:
        """Whether the class runs the assembly `asm` (admitted: every run's admission
        comes before any prepare)."""
        return asm in self.admitted

    def parts(self, asm, first):
        """Other local eliminations' private sums and foreign product ports."""
        local = {
            self.products[p].out: self.data[p]
            for p in self.assembled(asm)
            if p is not first
        }
        for ports in asm.products:
            if ports in local:
                a = local[ports]
                yield (a["S"], a["G"], *a["before"]), ()
            elif isinstance(ports[0].port, N.ReducedProduct):
                yield (), ports

    @property
    def choices(self):
        return self.policy.choices

    @property
    def form(self):
        return self.policy.choices.form

    def decide(self, name, reason, general=None):
        return self.policy.decide(name, reason, general)

    def operation(self, kind, factor=None):
        """The operation `compile` compiles a kernel of `kind` (of `factor`) under."""
        if kind == "class schur":
            return self.choices.operation("schur")
        return self.precisions.get(factor)

    def compile(self, kind, ir, factor=None, choices=None):
        """`ir` compiled under the record as it is settled now, with a factor's own
        card numbers (`Policy.fold`), a kernel of a class-scoped operation with its
        class-local addresses (`class_sums.scoped`)."""
        op = self.operation(kind, factor)
        # (the sums `sums` allocates and addresses: the operation's, never S's type)
        if "S" in ir.param_types and op is not None and op.class_local:
            ir = scoped(ir, self.choices.fold.address32)
        if kind in ("linearize", "linearize tile", "placed observation"):
            ir = K.guard_committed_cost(ir)
            ir = K.guard_committed_cost(ir, "PriorCost", "WRITE_PRIOR_COST")
        mine = self.folds[factor] if factor in self.folds else {}  # (no fold: none)
        if isinstance(self.kernels, frozenset):
            return made(
                "kernel", get_backend("triton").parameter_names, ir, self.kernels
            )
        self.kernels.choices = choices or self.choices.having(mine)
        return self.tell(self.kernels.compile(kind, ir))

    def tell(self, fn=None):
        """`fn`, after EXPLAIN's rows of the setup's declared elimination (`settle`)
        say what its kernels read, from its first kernel on (nothing before one is
        selected): arithmetic until one reads a row table (`regular.TABLES`), then
        those tables and their kernels."""
        if self.said is not None:
            at, name, why, read = self.said
            if at is None:
                at = len(self.buffers.settled)
                self.buffers.settled.append(None)
                self.said = at, name, why, read
            names = regular.TABLES & set(fn.fn.arg_names if fn else ())
            read |= {(t, fn.name) for t in names if fn.types[t][0] == "*"}
            said = ", ".join(f"{t} in {k}" for t, k in sorted(read))
            said = why or (said and "read by its kernels: " + said)
            line = (
                f"tables ({said})"
                if said
                else "arithmetic (the declared ordered owner runs)"
            )
            self.buffers.settled[at] = (self.owner, f"rows of {name}: {line}")
        return fn

    def built(self, kind, make, *args, factor=None, enabled=True, choices=None, **kw):
        """`compile(kind, make(*args, **kw), factor)`, the kernel taken from the class's
        menu by the call's form where it knows it, with no IR built (as
        `Kernels.built`). The form: `make`, its arguments and what `compile` reads
        besides the IR (the operation, the address width, the factor's folds: the
        kernel's options)."""
        if not enabled:
            return None
        dry = isinstance(self.kernels, frozenset)
        fold = self.choices.fold
        # Only live 32-bit gathers depend on kernel arguments in the registry.
        if dry and not (fold.index32 and fold.live_reads):
            return frozenset()
        mine = self.folds[factor] if factor in self.folds else {}
        record = choices or self.choices.having(mine)
        op, narrow = self.operation(kind, factor), fold.address32
        call = (kind, make, args, sorted(kw.items()), op, narrow)
        if dry:
            if menu := self.env.menu:
                known, _ = menu.builder(kind, call, self.kernels, record)
                if known is not None:
                    return frozenset(menu.kernels[known].fn.arg_names)
            return self.compile(kind, make(*args, **kw), factor)
        self.kernels.choices = record
        fn = self.kernels.built(
            kind, call, lambda: self.compile(kind, make(*args, **kw), factor, choices)
        )
        if kind == "retract" and self.learning_pivots:
            blocks = cards.pivot_values(
                self.policy.phase_base, self.policy.key, ("launch.retract_block",)
            )
            current = self.choices.launch.retract_block or 128
            fn.blocks = {b or 128 for (b,) in blocks} - {current}
        return self.tell(fn)  # (a kernel of the menu's too: what it reads is said)

    @property
    def learning_pivots(self):
        """An open class registers the launches of every landmark count its card's
        rows name: sealed, a scene of any of them finds its kernels (CLASSROWS)."""
        menu = self.kernels.menu
        return menu and not menu.sealed and self.policy.pivot_rows is not None

    def observation(self, kind, node, x, cols, mine, *args, **opts):
        """Compile the selected observation and register the declared owner forms (a
        sealed class's are: its menu's, `compiled.Menu`)."""
        f, k = x["f"], x["k"]

        def build(options, choices=None):
            return self.built(
                kind,
                K.observation,
                f,
                cols,
                mine,
                *args,
                factor=f,
                choices=choices,
                **options,
            )

        try:
            selected = build(opts)
        except kir.VerifyError as error:
            if not any(computed(a.field) for a in f.inputs):
                raise
            fix = "supply pixel rows or use the torch evaluator"
            refuse(self.owner, f.label, str(error), fix)
        owner = opts.get("owner")
        if (
            owner is None
            or self.env.device.type != "cuda"
            or isinstance(selected, frozenset)
            or self.kernels.sealed
        ):
            return selected
        path, current = traced(f).ins[x["mine"]].at.path, owner.affine
        forms = address_forms(path, owner.kinds is not None)
        forms = (current,) if building() else forms  # (a member's: its own form)
        held = self.owners[x["f"]]
        if not held["signatures"].is_cuda:
            return selected
        launches = []
        if self.learning_pivots and f in self.fold_facts:
            facts, pad = self.fold_facts[f]
            names = ("fold.rows", "fold.maxnreg")
            settled = self.choices.having(self.folds[f])
            for values in cards.pivot_values(
                self.choices, self.policy.key, names, facts
            ):
                fold = self.folds[f] | dict(zip(names, values))
                choices = self.choices.having(fold)
                block = (
                    held["block"]
                    if "back" in x
                    else self.rows(pad, "observation", len(traced(f).rows), local=fold)
                )
                if (
                    block != held["block"]
                    or choices.fold.maxnreg != settled.fold.maxnreg
                ):
                    launches.append((choices, held | {"block": block}))
        compose = opts.get("compose")
        for form in forms:
            fn, options = selected, opts
            if form != current:
                variant = owner.with_form(
                    form, node.gathers[k], self.choices.storage.member_major
                )
                options = dict(opts, owner=variant)
                fn = build(options)
            self.register_owner(fn, node, k, held, compose)
            for choices, other in launches:
                self.register_owner(build(options, choices), node, k, other, compose)
        return selected

    def placed_observations(self, node, x, opts, owner, places, prior, fixed, direct):
        dot = opts["compose"].dot
        linear = self.choices.operation("linearize:0")
        if (linear.arithmetic, linear.dot[1], dot[1]) != ("f32", "f32", "f32"):
            refuse("Gluon member", opts["name"], "placed dots require FP32")
        x["split"], kernels = [], []
        for place, width, bounds in placed_ranges(
            owner, places, prior, opts["compose"].pad, self.placement
        ):
            if place.slots and self.owners[x["f"]]["block"] > 32:
                refuse("Gluon member", opts["name"], "WarpRows supports 32 point lanes")
            tile_dot = (place.dot, "f32") if place.dot else dot
            product = opts["compose"]
            # The placed Gram uses one normalized row on both sides. Its scalar
            # columns participate in the same high/residual contraction.
            if place.dot:
                product = replace(
                    product, point=replace(product.point, lean=0), vectors=()
                )
            variant = replace(
                product, pad=width, dot=tile_dot, placement=place, owner_per_split=True
            )
            if place.slots:
                # Only these destinations exist in any physical signature of
                # this bucket. Keep the joined residual for the gradient reader.
                signatures = owner["signatures"][owner["tile"][bounds[:, 1] - 1, 0]]
                used = np.unique(signatures[signatures >= 0])
                dcol = direct
                kept = x["kept"] if "kept" in x else sum(len(cs) for _, cs in x["cols"])
                columns = tuple(
                    map(int, np.flatnonzero((dcol[used, :kept] >= 0).any(axis=0)))
                )
                # (`schur.recover`: a certified relation's source columns are
                # recovered from the basis, every basis column the coefficient
                # reads kept, a held one included)
                basis = self.choices.schur.recover and admit(
                    x["f"], x["cols"], kept, dcol[used, :kept]
                )
                if basis:
                    columns = tuple(sorted({*columns, *basis.sources}))
                cross = self.choices.schur.recover_cross
                cross = bool(basis) and (cross is True or cross == "auto")
                if cross and not basis.cross_disjoint(places[used]):
                    if self.choices.schur.recover_cross is True:
                        refuse(
                            "schur.recover_cross",
                            True,
                            "a latent cross row aliases another column's place",
                            "disable schur.recover_cross or use distinct cross places",
                        )
                    cross = False
                variant = replace(
                    variant,
                    direct_columns=columns + (kept,),
                    recovery=basis or None,
                    recover_cross=cross,
                )
            # As with scene facts such as meeting columns, a formal class can
            # declare a wider extent or disable the specialization with zero.
            signatures = owner["signatures"][owner["tile"][bounds[:, 1] - 1, 0]]
            used = np.unique(signatures[signatures >= 0])
            sources = owner["tile"][bounds[:, 1] - 1, 0]
            if not used.size:
                refuse("Gluon member", opts["name"], "empty used signatures")
            maximum = int(places[used].max())
            if prior is not None:
                maximum = max(maximum, int(prior[sources, 0].max()))
            subject = (self.subject(node.eliminate, x["k"]), place.extent)
            required = row_blocks(
                places[used], prior[sources] if prior is not None else None
            )

            def covered(v, member):
                # Choose the extent with its recorded mask: selecting an extent
                # first must not discard the only member whose mask covers us.
                support = member.seen.get(("schur.row_support", subject))
                return type(v) is int and (
                    v == 0
                    or maximum < v <= width
                    and checked_row_support(support, required, v)
                )

            live = fact(
                "schur.live_rows",
                subject,
                maximum + 1,
                "cover",
                covers=covered,
                check="schur.live_rows writer extent / schur.row_support writer pairs",
            )
            live = checked_live_rows(
                live,
                width,
                places[used],
                prior[sources] if prior is not None else None,
                direct[used],
                declared=declared("schur.live_rows"),
            )
            disjoint = prior is None or all(
                prior[source, 0] < 0
                or not (places[ids[ids >= 0]] == prior[source, 0]).any()
                for source, ids in zip(sources, signatures, strict=True)
            )
            support = (
                fact(
                    "schur.row_support",
                    subject,
                    sparse_row_support(required, live),
                    "superset",
                    covers=lambda v, member: checked_row_support(v, required, live),
                )
                if live
                else None
            )
            if not checked_row_support(
                support, required, live, declared=declared("schur.row_support")
            ):
                support = None
            variant = replace(
                variant, live_rows=live, row_support=support, prior_disjoint=disjoint
            )
            options = opts | {"compose": variant}
            if place.dot:
                options["dot"] = tile_dot
            fn = self.observation(
                "placed observation",
                node,
                x,
                x["cols"],
                x["mine"],
                fixed_widths=fixed,
                **options,
            )
            if (
                live
                and self.env.device.type == "cuda"
                and not isinstance(fn, frozenset)
                and (held := self.owners[x["f"]])["signatures"].is_cuda
            ):
                padded = replace(variant, live_rows=0, row_support=None)
                fallback = self.observation(
                    "placed observation",
                    node,
                    x,
                    x["cols"],
                    x["mine"],
                    fixed_widths=fixed,
                    **(options | {"compose": padded}),
                )
                paired = self.register_owner(
                    fn, node, x["k"], held, variant, resources=True
                )
                bands = self.register_owner(
                    fallback, node, x["k"], held, padded, resources=True
                )
                if any(a.spills > b.spills for a, b in zip(paired, bands, strict=True)):
                    fn, variant = fallback, padded
            requests = {
                field: (
                    fact("fold." + field, subject, True, "off")
                    if place.exchange_applicable
                    else False
                )
                for field in ("exchange", "split")
            }
            for field, use in requests.items():
                if type(use) is not bool:
                    refuse("fold." + field, use, "a boolean exchange request")
            for field, use in requests.items():
                name = "fold." + field
                if not use:
                    continue
                held = (
                    self.owners[x["f"]]
                    if self.env.device.type == "cuda" and not isinstance(fn, frozenset)
                    else None
                )
                if held is None or not held["signatures"].is_cuda:
                    for key, request in requests.items():
                        if request and declared("fold." + key):
                            refuse(
                                "fold." + key,
                                request,
                                "compiled resource check needs a live device",
                            )
                    break
                from dsolve.compiler.kernel.shared import resource_variant

                proposed = replace(
                    variant, placement=replace(variant.placement, **{field: True})
                )

                def build():
                    return self.observation(
                        "placed observation",
                        node,
                        x,
                        x["cols"],
                        x["mine"],
                        fixed_widths=fixed,
                        **(options | {"compose": proposed}),
                    )

                def measure(candidate):
                    return self.register_owner(
                        candidate, node, x["k"], held, proposed, resources=True
                    )

                before = self.register_owner(
                    fn, node, x["k"], held, variant, resources=True
                )
                selected = resource_variant(
                    before, build, measure, name, declared(name)
                )
                if selected is None:
                    if (
                        field == "exchange"
                        and requests["split"]
                        and declared("fold.split")
                    ):
                        continue
                    break
                fn, variant = selected, proposed
            banks = fact("schur.row_banks", subject, 2 if place.slots else 1, "prefer")
            if type(banks) is not int or banks not in (1, 2):
                refuse("schur.row_banks", banks, "expected one or two row banks")
            if banks == 2:
                held = (
                    self.owners[x["f"]]
                    if self.env.device.type == "cuda" and not isinstance(fn, frozenset)
                    else None
                )
                if held is None or not held["signatures"].is_cuda:
                    if declared("schur.row_banks"):
                        refuse(
                            "schur.row_banks",
                            banks,
                            "compiled resource check needs a live device",
                        )
                else:
                    from dsolve.compiler.kernel.shared import resource_variant

                    proposed = replace(variant, row_banks=2, row_reuse_only=True)

                    def build():
                        return self.observation(
                            "placed observation",
                            node,
                            x,
                            x["cols"],
                            x["mine"],
                            fixed_widths=fixed,
                            **(options | {"compose": proposed}),
                        )

                    def measure(candidate):
                        return self.register_owner(
                            candidate, node, x["k"], held, proposed, resources=True
                        )

                    before = self.register_owner(
                        fn, node, x["k"], held, variant, resources=True
                    )
                    selected = resource_variant(
                        before,
                        build,
                        measure,
                        "schur.row_banks",
                        declared("schur.row_banks"),
                    )
                    if selected is not None:
                        fn, variant = selected, proposed
            if (
                place.extent
                and self.env.device.type == "cuda"
                and not isinstance(fn, frozenset)
                and (held := self.owners[x["f"]])["signatures"].is_cuda
            ):
                before = self.register_owner(
                    fn, node, x["k"], held, variant, resources=True
                )
                for loads in candidate_sets(
                    place, tile_prefetch=self.choices.schur.tile_prefetch
                ):
                    if loads == ("value",) and "tile" not in variant.placement.loads:
                        continue
                    placement = replace(
                        variant.placement, loads=(*variant.placement.loads, *loads)
                    )
                    candidate = replace(variant, placement=placement)
                    from dsolve.compiler.kernel.shared import resource_variant

                    def build():
                        return self.observation(
                            "placed observation",
                            node,
                            x,
                            x["cols"],
                            x["mine"],
                            fixed_widths=fixed,
                            **(options | {"compose": candidate}),
                        )

                    def measure(trial):
                        nonlocal after
                        after = self.register_owner(
                            trial, node, x["k"], held, candidate, resources=True
                        )
                        return after

                    after = ()
                    trial = resource_variant(
                        before,
                        build,
                        measure,
                        "loads",
                        accept=lambda b, a: preserves_resources(
                            b, a, loads[0] if len(loads) == 1 else None
                        ),
                    )
                    if trial is not None:
                        fn, variant, before = trial, candidate, after
            if (
                self.env.device.type == "cuda"
                and not isinstance(fn, frozenset)
                and (held := self.owners[x["f"]])["signatures"].is_cuda
            ):
                baseline = self.register_owner(
                    fn, node, x["k"], held, variant, resources=True
                )
                from functools import partial
                from dsolve.compiler.kernel.shared import resource_variant

                # Compile each candidate against the selected fallback on this card.
                # Checked rounding reuses fragment words; chains add eight sums.
                changes = []
                if tile_dot[0] == "tf32x3":
                    single = 0 < place.extent <= place.warps and not variant.point.lean
                    if variant.checked_rounding and single:
                        changes.append(("checked_rounding",))
                    # A single view round keeps the replicated FP64 cost lanes:
                    # changing their ownership costs more than checked rounding saves.
                    # Three nearly full view rounds repay the independent sums;
                    # both a shorter extent and baseline spills lost in probes.
                    if place.extent >= 3 * place.warps - 1 and all(
                        r.spills == 0 for r in baseline
                    ):
                        changes.append(("mma_chains",))
                if (
                    held["block"] == 32
                    and place.warps <= 4
                    and place.extent >= 3 * place.warps - 1
                    and variant.cost_reassociate
                    and variant.split_costs
                ):
                    changes.append(("warp_cost",))
                if (
                    tile_dot[0] == "tf32x3"
                    and place.warps > 4
                    and 2 * place.warps < place.extent < 3 * place.warps - 1
                    and held["block"] == 32
                    and variant.cost_reassociate
                    and variant.split_costs
                    and all(r.spills == 0 for r in baseline)
                ):
                    # In this partial third round neither lever alone paid back;
                    # compile and admit the measured pair without an intermediate.
                    changes.append(("mma_chains", "warp_cost"))
                for fields in changes:
                    candidate = replace(
                        variant,
                        placement=replace(
                            variant.placement, **dict.fromkeys(fields, True)
                        ),
                    )
                    build = partial(
                        self.observation,
                        "placed observation",
                        node,
                        x,
                        x["cols"],
                        x["mine"],
                        fixed_widths=fixed,
                        **(options | {"compose": candidate}),
                    )

                    def measure(trial):
                        return self.register_owner(
                            trial, node, x["k"], held, candidate, resources=True
                        )

                    trial = resource_variant(
                        baseline, build, measure, "schur." + fields[0]
                    )
                    if trial is not None:
                        fn, variant, baseline = trial, candidate, measure(trial)
            kernels.append(fn)
            grid = self.placed_split(fn, node, x, variant, bounds)
            key = f"point ranges {place.extent}"
            table = self.table(key, cut_ranges(bounds, grid), FOLD, dtype="int32")
            x["split"].append((grid.grid, table))
        return kernels

    def placement(self, views):
        """The placed bucket of `views` views on this card: the warps and register cap
        of its card row under the hints (`cards.placed`), else the record's general
        placement. A keyed bucket's warps fit its view slots."""
        arch, stack, rows = self.policy.key
        card = cards.placed(self.choices, arch, stack, views, rows)
        record = self.choices if card is None else card[0]
        warps, slots = record.schur.placed_warps, 1 << (views - 1).bit_length()
        if card is not None and warps > slots:
            why = f"the placed bucket of {views} views keys {slots} view slots, "
            why += "and its program runs at most a warp a slot"
            refuse("schur.placed_warps", warps, why, f"set it at most {slots}")
        return ObservationProducts.warp_rows(views, record.schur, card is not None)

    def placed_split(self, fn, node, x, variant, bounds):
        """The selected fold's split on this card (`kir.SplitGrid.filled`): its SMs
        times the binary's CTAs an SM are the CTAs it holds at once. Without a binary
        on a device (a dry launch, whose sizes only bound the memory) the most parts
        any card's split takes: one tile a CTA."""
        tiles = bounds[:, 1] - bounds[:, 0]
        if (
            self.env.device.type != "cuda"
            or isinstance(fn, frozenset)
            or not (held := self.owners[x["f"]])["signatures"].is_cuda
        ):
            return kir.SplitGrid(len(tiles), int(tiles.max()))
        facts = self.register_owner(fn, node, x["k"], held, variant, resources=True)
        # (0: unread, or a binary no SM holds, which fails at its launch)
        per_sm = max(1, min(f.ctas_per_sm for f in facts))
        return kir.SplitGrid.filled(tiles, multiprocessors(self.env.device) * per_sm)

    def register_owner(self, fn, node, k, owner, compose=None, *, resources=False):
        """Register the placed operand types and static widths without launching."""
        import torch

        opt = self.choices
        types = {
            **{code: getattr(torch, name) for name, code in NATIVE_TYPES.items()},
            "i1": torch.bool,
            "i32": torch.int32,
            "u32": torch.uint32,
            "i64": torch.int64,
        }
        args = {
            n: types[t[1:]] if t.startswith("*") else 0 for n, t in fn.types.items()
        }
        # Structural tables use the class's placed index width.
        index = owner["rows"] if owner["rows"] is not None else owner["tile"]
        args.update({n: index.dtype for n, t in fn.types.items() if t == "*i64"})
        gathers = node.gathers[k] + (
            node.gathers[1] if compose and compose.prior else ()
        )
        for i, gather in enumerate(gathers):
            spec = self.buffers.specs[gather.buffer]
            v = f"V{i}"
            args[v] = (
                torch.float32
                if (opt.fold.inputs32 or v in fn.scalar_tables)
                and not native(getattr(gather.buffer.port, "field", None))
                else getattr(torch, spec.dtype)
            )
            K.bind_grid(args, i, gather)
            args[f"S{i}"] = math.prod(spec.shape[1:])
            args[f"I{i}"] = torch.int32 if opt.fold.index32 else torch.int64
        for i, _ in enumerate(node.fixed[k] or ()):
            args[f"FI{i}"] = torch.int64
        for i, _ in enumerate(node.stored[k]):
            args[f"HI{i}"] = torch.int64
        block = owner["block"]
        args["B"] = block
        signatures, measured = [], []
        for cost in (False, True) if "WRITE_COST" in fn.fn.arg_names else (None,):
            args["WRITE_COST"] = cost
            if compose and compose.prior:
                flags = ("WRITE_COST", "WRITE_PRIOR_COST")
                for flag, factor in zip(flags, node.factors, strict=True):
                    args[flag] = cost or opt.having(self.folds[factor]).fold.keep_cost
            for take in (False, True) if compose else (None,):
                args["TAKE"] = take
                signatures.append([args[n] for n in fn.fn.arg_names])
        with torch.cuda.device(owner["signatures"].device):
            options = fn.launch_options(block)
            # The candidate's specializations compile side by side, then register.
            fn.backend.compile_ahead(fn.fn, signatures, **options)
            for signature in signatures:
                binary = made(
                    "registration",
                    fn.backend.register_signature,
                    fn.fn,
                    signature,
                    **options,
                )
                if resources:
                    measured.append(fn.backend.resources(binary))
        return tuple(measured)

    def table(self, name, values, readers, dtype="int64", host=False, **options):
        """A table of host integers, the structure's (`Buffers.table`; `forms`: its
        reader reads a host form, `segments.at`; `again`: its entries under another
        budget's windows, `_Again`)."""
        opt, where = self.choices.tables, Residency.HOST if host else Residency.DEVICE
        narrow = fact("tables.narrow", self.owner, opt.narrow, "off")
        kept = dict(dtype=dtype, narrow=narrow, share=opt.shared, residency=where)
        kept.update(shape_only=self.choices.schur.products == "class", **options)
        at = (self.owner, self.at + name, values, Lifetime.PREPARED, readers)
        return self.buffers.table(*at, **kept, memo=self.memo)

    def prefix(self, field):
        return self.prefixes.get(field) or label(field) + "."

    def phase_buffer(self, layout, make, name, *spec):
        """One registry allocation for sequential uses with identical declarations."""
        name = self.at + name
        if layout is None or self.phase_work is None:
            return make(self.owner, name, *spec)
        key = (name, spec, layout)
        if key not in self.phase_work:
            self.phase_work[key] = make(self.owner, name, *spec)
        return self.phase_work[key]

    def own(
        self,
        name,
        shape,
        readers,
        writers,
        dtype="float64",
        life=Lifetime.STEP,
        phase=None,
        holds=None,
        again=None,
    ):
        """A zeroed buffer. Sequential phases can share one with the same layout, or
        the storage of the holders of `holds`'s likes (`Buffers.own`), never both.
        `again`: its entries under another budget's windows (`Buffers.own`)."""
        if phase is not None and holds is not None:
            raise ValueError(f"{self.at}{name}: phase= and holds= both share it")
        make = lambda *spec: self.buffers.own(*spec, holds=holds, again=again)
        return self.phase_buffer(
            phase, make, name, dtype, tuple(shape), life, readers, writers
        )

    def scratch(self, name, shape, reader, field=None):
        share = self.choices.storage.shared_lifetimes
        phase = () if share else None
        # Keep the walk's large block available for the pivot's stop and retract.
        if field is not None and self.walk_fields and field not in self.walk_fields:
            share = False
        return self.phase_buffer(
            phase, self.buffers.scratch, name, "float64", shape, reader, share
        )

    def held(self, windows, name, shape, readers, writers, dtype, capacity=None):
        """A buffer the elimination's windows declare under a budget (a window's, or
        carried across them: `Buffers.window`), without one its own. Sequential
        phases share whole sums (cleared by `phase.initialize`) and take prefixes
        of the largest cross (cleared by `launch.linearize` at each window)."""
        if windows.budget is None:
            return self.own(name, shape, readers, writers, dtype)
        at = (self.owner, windows, self.at + name, readers, writers)
        b = windows.declaration.buffers.get(self.at + name)
        once = self.phase_work is not None and (
            capacity is not None or getattr(b, "whole", False)
        )
        size = windows.shape(self.at + name) if capacity is None else capacity
        key = ("window", self.at + name, dtype, size)
        like = self.phase_work.get(key) if once else None
        made = self.buffers.window(*at, like=like, capacity=capacity)
        if capacity is not None:
            made = made[: shape[0]]
        if once:
            self.phase_work.setdefault(key, Held(self.owner, self.at + name))
        if str(made.dtype) != "torch." + dtype:
            raise ValueError(f"{self.at}{name}: declared {made.dtype}, made {dtype}")
        return made.view(shape)

    def admit(self, nodes):
        """The structural part of `nodes`' prepare (module docstring)."""
        from .launch import declared

        self.index(nodes)
        first = [x for x in self.linearizations.values() if any(x is n for n in nodes)]
        for n in first + [n for n in nodes if all(n is not x for x in first)]:
            if n not in self.admitted:
                eliminates = any(n is x for x in first)
                self.admitted[n] = self.structure(n) if eliminates else self.check(n)
                if eliminates:
                    freeze_tables((self.admitted[n], self.hosts))
        return declared(self, nodes)

    def reuse_admission(self, source):
        """Give a second registry the same phase's settled host facts.

        Both launches read the admitted tables. Each has its own placements,
        proof memo, buffers and kernels. The policy's notes can grow at launch.
        """
        self.policy = copy(source.policy)
        self.policy.notes = source.policy.notes.copy()
        self.admitted = source.admitted.copy()
        self.hosts = source.hosts.copy()
        self.folds, self.fold_facts = source.folds.copy(), source.fold_facts.copy()
        self.pairs, self.pair_nodes = source.pairs.copy(), source.pair_nodes.copy()
        self.partial, self.records = source.partial.copy(), source.records.copy()
        self.apart = source.apart.copy()
        self.majored = source.majored.copy()
        self.owner_splits = source.owner_splits  # (one dict: the launch reads them)
        return self

    def owner_split(self, f, windows, tiles, rows):
        """`windows.split(tiles, rows)` of the owner fold of `f`: made once for the
        admitted windows and owner tiles, by the admission's dry launch, whose setup
        shares this one's admission (`reuse_admission`), then read by the launch."""
        held = self.owner_splits.get(f)
        if held is None or held[0] is not windows or held[1] is not tiles:
            split = windows.split(tiles, rows)
            for a in split:
                if isinstance(a, np.ndarray):
                    freeze(self.memo, a)  # one narrowing for both launches
            held = self.owner_splits[f] = windows, tiles, rows, split
        elif held[2] is not rows and not np.array_equal(held[2], rows):
            raise AssertionError("an owner fold's tiles split under other rows")
        return held[3]

    def unread(self, nodes):
        """A hint of a choice that no run of the class reads, refused by name
        (`A.READ_BY`, `A.ELIMINATION`): `nodes`, every node of the class's runs on the
        plan, each admitted (`Implementation.admitted`)."""
        kinds, opt = {_kind(n) for n in nodes}, self.choices
        ops, read = dict(opt.operations), dict(A.READ_BY)
        if not kinds & set(A.ELIMINATING):
            what = "the elimination, its back-substitution or its merit"
            mine = sorted(n for n in opt.hints if n.partition(".")[0] in A.ELIMINATION)
            read |= {n: (A.ELIMINATING, what) for n in mine if n != "schur.products"}
        for name, (readers, what) in read.items():
            if kinds & set(readers):
                continue
            why = f"not read by the class {self.owner.partition('#')[0]}: "
            why += f"{what} reads it, and the class runs none on this plan"
            op = name.partition("[")[2].partition("]")[0]
            if op in ops and ops[op].fusion is not None:  # (no record of hints)
                refuse(name, ops[op].fusion, why, "drop the operation's fusion")
            if name in opt.hints:
                self.decide(name, why)  # (`Policy.drop`: a hint, refused)

    def check(self, node):
        """A stage's refusals, and the choices it decides, before anything is made: the
        back-substitution's and the merit's over the class's own elimination, the
        merit's reads (`repacks`)."""
        opt = self.choices
        stored = opt.schur.products == "destination"
        if (
            isinstance(node, N.Damp)
            and opt.solve.destination == "block_csr"
            and self.buffers.specs[node.system].pattern is not None
        ):
            why = "the generated damp reads and writes the dense system"
            D.refuse(
                "the generated Damp", why, "the block solve on Damp+Factorize+Solve"
            )
        if isinstance(node, N.Backsub) and not node.stages:  # (a stage's: ports)
            if node.pivots not in self.linearizations:
                why = (
                    "its back-substitution reads the pivots and the rows as the "
                    "class's own elimination keeps them (Launch.private), and another "
                    "implementation runs the elimination"
                )
                change = "cover the elimination with the class too (Hints.use)"
                asked = f"Backsub of {node.pivots.port.field.label}"
                raise Refused([Refusal("not_built", self.owner, asked, why, change)])
            if not opt.backsub.owner and not stored:
                why = "the general back-substitution is not built on the generated "
                why += "classes with the products of a class"
                general(opt, "backsub.owner", "the owner back-substitution", why)
        if isinstance(node, N.Evaluate):
            node = self.paired(node)
            if not G.owned(self, node):
                return None  # (the general merit: `G.costs`)
            if not opt.merit.owner:
                why = "the general merit is not built on the generated classes"
                why += " with the products of a class"
                general(opt, "merit.owner", "the owner merit", why)
            for f in (f for f in node.factors if f not in self.hosts):
                lin = [x for x in self.eliminations if f in x.factors]
                if not lin:
                    why = (
                        "its merit runs over the owner tables of the class's "
                        "elimination of the factor, and the phase eliminates no field "
                        "of it"
                    )
                    change = 'set Hints.use["Evaluate"] to "torch"'
                    asked = f"Evaluate of {label(f)}"
                    raise Refused(
                        [Refusal("not_built", self.owner, asked, why, change)]
                    )
                self.apart.setdefault(node, []).append(lin[0].pivots)
            for k, f in enumerate(() if node in self.apart else node.factors):
                stored = node.stored[k] if opt.fold.hoists else ()
                owner = self.hosts[f]
                kinds, _ = self.proved(owner, node.gathers[k], stored, node.fixed[k])
                repacks(self, kinds, node.gathers[k], owner)
        if isinstance(node, N.Sample):  # (it reads its gathers, in no member loop)
            read = {g.buffer for gs in node.gathers for g in gs} & self.majored
            why = A.release_source(
                sorted(f"{label(b.port.field)} (Sample)" for b in read)
            )
            if opt.storage.release_source:
                opt = self.decide("storage.release_source", why)
        if isinstance(node, N.Sample) and opt.fold.inputs32:
            why = "the generated Sample reads its inputs in fp64 (fold.inputs32 casts)"
            asked = "Sample under fold.inputs32"
            change = "run Sample on torch, or leave fold.inputs32 off"
            raise Refused([Refusal("not_built", self.owner, asked, why, change)])
        return None

    def proved(self, owner, gathers, stored, fixed):
        """(kinds, tables) of a fold's or a merit's inputs over the owner tables
        (`owned.reads`; none without `fold.class_reads`)."""
        opt, specs = self.choices, self.buffers.specs
        if not opt.fold.class_reads:
            return {}, {}
        paths = {f"I{i}": g.path for i, g in enumerate(gathers)}
        paths |= {f"HI{i}": g.path for i, g in enumerate(stored)}
        if opt.fold.class_fixed:
            paths |= {f"FI{i}": g.path for i, g in enumerate(fixed or ())}
        one = {f"I{i}" for i, g in enumerate(gathers) if specs[g.buffer].shape[0] == 1}
        one = one if opt.fold.uniform_reads else ()
        return reads(owner, self.env.checked_inputs, paths, one, self.memo)

    def prepare(self, nodes):
        """{node: its setup} of `nodes`, admitted first, their eliminations before the
        other stages. Called a run at a time, each kept in `made`."""
        self.admit(nodes)
        first = [x for x in self.linearizations.values() if any(x is n for n in nodes)]
        out = {}
        for n in first + [n for n in nodes if all(n is not x for x in first)]:
            if n not in self.made:  # (a node two runs hold: made once, reused)
                # (a node's names: its own, numbered across the runs)
                self.at = f"{type(n).__name__.lower()}{len(self.made)}."
                self.made[n] = self.stage(n)
            out[n] = self.made[n]
        return out

    def stage(self, node):
        """The setup of one covered node (None: its work is an elimination's)."""
        if isinstance(node, N.Linearize) and node.eliminate is None:
            from dsolve.compiler.generator.camera_factors import observations

            return observations(self, node)
        if any(node is x for x in self.linearizations.values()):
            return self.eliminate(node)
        if isinstance(node, N.Refresh):
            return self.refresh(node)
        if isinstance(node, N.Damp):
            return self.damp(node)
        if isinstance(node, N.Backsub):  # (a stage's reads the plan's ports alone)
            return None if node.stages else self.backsub(node)
        if isinstance(node, N.Evaluate):
            return self.merit(node)
        if isinstance(node, N.Assemble):  # (the columns of the blocks other runs wrote)
            from .phase import RowDestination

            port, others = node.system.port, self.others(node)
            cols = [columns(self.env, b.port, port) for b in others]
            n = self.env.spans(port)[None]
            pattern = self.buffers.specs[node.system].pattern
            tables = [
                RowDestination(
                    c,
                    n,
                    pattern,
                    lambda key, v, k=k: self.table(f"direct{k}.{key}", v, HOST),
                )
                for k, c in enumerate(cols)
            ]
            return list(zip(others, tables, strict=True))
        return None

    def narrow(self, node, k, fns, offset=0):
        """The rows of `node`'s inputs of factor `k` that a kernel of `fns` reads, made
        at prepare, so that a launch makes none (`Work.inputs`): a gather's as 32-bit
        tables (`fold.index32`, `rows32`), else, as a fixed or stored input's, the
        64-bit rows the evaluators' context keeps (`ExecutionContext.rows`). A launch
        binds what `live` names, so an input no kernel reads has no table (an owner
        kernel reads its class tables). An eager launch makes its own 64-bit rows."""
        named, resolve = live(fns, self.choices), self.env.checked_inputs.resolve
        index32, gathers = self.choices.fold.index32, node.gathers[k]
        if offset and named is not None:
            named = {
                f"{p}{i}"
                for i in range(len(gathers))
                for p in "VIS"
                if f"{p}{offset + i}" in named
            }
        stored = node.stored[k] if self.choices.fold.hoists else ()
        sides = (("V", "I", () if index32 else gathers), ("F", "FI", node.fixed[k]))
        # The execution context keeps its own 64-bit tables only for a real launch.
        capturable = self.choices.launch.device_scalars and not isinstance(
            self.kernels, frozenset
        )
        for value, rows, inputs in (*sides, ("H", "HI", stored)) if capturable else ():
            for i, g in enumerate(inputs or ()):
                if named is None or {f"{value}{i}", f"{rows}{i}"} <= named:
                    self.env.rows(g.path)
        for i, g in enumerate(gathers) if index32 else ():
            read = named is None or f"I{i}" in named
            if read and g.path not in self.rows32:
                name, readers = f"rows32.{len(self.rows32)}", OWNER + G.COSTS
                form = regular.gathered(self.env.checked_inputs, g.path)
                rows = resolve(g.path) if form is None else form  # (no host rows)
                self.rows32[g.path] = self.table(name, rows, readers, "int32")
        return named

    def arithmetic(self, k):
        """The arithmetic factor `k`'s fold kernels compute in (`K.observation`): its
        operation's under an operation record, else the observation dtype."""
        opt = self.choices
        if not opt.operations:
            return opt.observation_dtype
        precision = opt.operation(f"linearize:{k}")
        return precision.expression or precision.arithmetic

    def walk_tiles(self, facts, d):
        """The class Schur's tiling (`eliminate` makes its tables from it, `structure`
        admits its tile bases): (the output tile, the rows a program, whether the owner
        walk runs, the rows a tile)."""
        opt, pad = self.choices, facts.pad
        scalar = d == 1 and opt.schur.normalize and not facts.vectors
        output = min(pad, opt.schur.tile) if scalar and not opt.schur.upstream else 0
        if output and pad % output:  # (a fact of the row: its tiles cover it)
            why = f"{output}-wide output tiles do not cover the {pad}-wide padded row"
            refuse("schur.tile", opt.schur.tile, why)
        B = self.rows(pad, "schur", 2 * d)
        if opt.schur.point_products:
            point_addresses(opt.form.layout, facts.vectors)
        if opt.schur.point_products or opt.schur.compose:
            # The tile covers every column and each point occurs in exactly one tile.
            return output, min(B, 16), False, min(B, 16)
        B = min(16, B) if opt.schur.tile and not output else B
        # (an owner's rows in `schur.ranges` ranges of whole steps)
        walk = bool(opt.schur.ranges and output)
        steps = -(-int(facts.sets.count.max()) // (opt.schur.ranges * B)) if walk else 1
        return output, B, walk, steps * B if walk else min(opt.fold.rows or 128, B)

    def cross_rows(self, facts, sized, windows) -> tuple:
        """(each row's entry, its lanes, the counts, the entries) of the class-major
        cross rows (`form.layout` classpos or classrow): whole, or under a budget each
        row's place in its window (`windowed.layout`, which proves the addresses)."""
        opt, sets = self.choices, facts.sets
        if self.budget is None:
            four = 4 if opt.form.layout == "classrow" else 1
            count = sized.last if opt.form.layout == "classrow" else sized.lanes4 // 4
            if sized.local is None:  # (the declared rows: a run's entries a piece)
                eat, en = regular.cross(sets.runs, sized, opt.form.layout)
                return eat, en, count, int(sized.sizes.sum())
            eat = (sized.base[sets.of] + sized.local * sized.wide[sets.of]) // four
            return eat, sized.lanes4[sets.of], count, int(sized.sizes.sum())
        at = (windows, sets, sized.last, opt.schur.row_pad, self.at + "E")
        return *windowed.layout(*at), windows.entries[self.at + "E"]

    def gathered(self):
        """The gathered tables' types as the fold and merit kernels read them."""
        return dict(
            inputs32=self.choices.fold.inputs32, tables32=self.choices.fold.index32
        )

    def fold_options(self, node, x, owned) -> dict:
        """The options every route hands factor `x`'s fold kernels (`K.observation`):
        the record's, the factor's own precision and storage, and its inputs whose
        stores `owned` proves have one writer."""
        opt, k = self.choices, x["k"]
        precision = opt.operation("linearize:" + str(k))
        opts = dict(
            index32=opt.fold.address32,
            affine_places=opt.fold.affine_places,
            form=opt.form,
            reduced=opt.schur.products == "destination",
            owned=tuple(i for j, i in sorted(owned) if j == k),
            pad=x.get("pad"),
            dot=opt.observation_dot,
            gradient=opt.fold.gradient_apart,
            lower_reads=opt.fold.lower_reads,
            arithmetic=self.arithmetic(k),
            member_fp64=opt.storage.member_fp64,
            direct_layout=opt.fold.direct_layout,
            stored=node.stored[k] if opt.fold.hoists else (),
            precision=precision,
            storage=x["storage"],
            precision_boundaries=opt.precision_boundaries,
            destination=opt.solve.destination,
            identity_reads=opt.fold.live_reads,
            stage=L.stage(node, k, self.env),
            **self.gathered(),
        )
        if opt.operations:
            opts.update(dot=precision.dot)
        return opts

    def rows(self, pad, kind, tiles, factor=None, *, local=None):
        if (
            kind == "schur"
            and self.choices.schur.tile
            and not self.choices.schur.point_products
        ):
            pad = min(pad, self.choices.schur.tile)  # (wider: the whole row)
        dot = (
            self.choices.observation_dot
            if kind == "observation"
            else self.choices.schur_dot
        )
        if self.choices.operations:
            dot = self.choices.operation(
                "linearize:0" if kind == "observation" else "schur"
            ).dot
        most = 65536 // (tiles * (8 if dot[1] == "f64" else 4) * pad)
        if most < 1:
            why = "it exceeds the 64 KiB shared-memory budget (it needs column tiling)"
            change = "run the elimination on another implementation (Hints.use)"
            asked = f"a {kind} operand of {tiles} tiles x {pad} ({dot[1]})"
            raise Refused([Refusal("not_built", self.owner, asked, why, change)])
        # (its fact checks, the reader's: a program's rows are a `tl.arange`, and a
        # Schur tile's are the K of an fp32 `tl.dot`. The refusal names the choice
        # that set them: the rows, or the output tile whose budget bound them)
        name = (
            "schur.rows" if kind == "schur" and self.choices.schur.rows else "fold.rows"
        )
        most = 1 << (most.bit_length() - 1)
        local = self.folds.get(factor) if local is None else local
        asked = local[name] if local and name in local else self.choices.get(name)
        rows = min(asked or 128, 128, most)
        if rows < 8 and kind == "schur" and dot[1] == "f32" or rows & (rows - 1):
            if most == rows < 128 and pad == self.choices.schur.tile:
                name = "schur.tile"
            why = f"{rows} rows a program: not a power of two (a Triton arange)"
            if not rows & (rows - 1):
                why = f"Triton's fp32 dot needs K >= 8: {rows} rows a Schur tile"
            refuse(name, self.choices.get(name) if name == "schur.tile" else asked, why)
        if self.choices.schur.compose and kind == "observation":
            return min(rows, 32)
        return rows

    def subject(self, field, *role):
        """A phase's elimination and, within it, the factor or table role."""
        return self.owner, self.env.pb.nodes.index(field), *role

    def specialize(self, node, env, lay, d, n, w):
        """The specialization records of this elimination, settled from the plan's facts
        before anything is allocated or compiled: (the choices, the class rows' facts).
        Host tables only in here. What a present record's choice still asks of a table's
        contents (an address width, affine places) is decided when
        that table exists, before the kernel that reads it is compiled, and never
        removes a record."""
        opt, specs = self.choices, self.buffers.specs
        if opt.schur.products != "class":
            why = "the generated classes build the products of a class, or the stored "
            why += "route's"
            change = "set it to class or destination"
            refuse("schur.products", opt.schur.products, why, change)
        system = self.asm[node.pivots].system
        port = system.port
        R = env.spans(port)[None]
        shape = (R, R) if specs[system].pattern is None else specs[system].shape
        dest = replace(specs[system], shape=shape, dtype="float64")
        check_sizes({f"{self.owner}.{self.at}S": dest}, env.device)
        # (the free one-row shared fields)
        free = sorted(
            label(f) for f, cs in port.columns if cs and env.size(f.space) == 1
        )
        outside = (
            A.shape_class(
                opt.launch.shape,
                opt.schur.products,
                d,
                opt.form,
                len(node.factors),
                free,
            )
            if opt.launch.shape
            else None
        )
        # (a class is a statement about the plan: its defaults and numbers never run
        # outside it)
        if outside:
            why = f"does not apply: {outside}"
            refuse("launch.shape", opt.launch.shape, why, "name the plan's class")
        # (the owner fold's facts: one eliminated row an observation, its fan-in. A
        # factor may leave rows out where another that keeps a column has them all: it
        # takes the step, `backsub`)
        extents = {}
        for f in node.factors if opt.fold.owner == "eliminated" else ():
            paths = [x.at.path for x in traced(f).ins if x.at.field is node.eliminate]
            extents[f] = env.checked_inputs.owner_extent(paths, n, self.memo)
        partial = {f for f, (_, (least, most)) in extents.items() if most and not least}
        self.partial[node.pivots] = partial
        crossed = {f for f, b in zip(node.factors, node.direct) if b is not None}
        for same, extent in extents.values():
            at = opt.schur.products, d, same, extent, opt.fold.class_reads
            why = A.owned_fold(*at, partial=bool(crossed - partial))
            opt = self.decide("fold.owner", why)
        # (no retraction is fused here: the cover's)
        if opt.backsub.owner:
            crossed = [
                opt.operation(f"linearize:{k}")
                for k, direct in enumerate(node.direct)
                if direct is not None and direct.port.cols
            ]
            opt = self.decide(
                "backsub.owner", A.owner_backsub(crossed, opt.backsub_dtype, False)
            )
            if opt.backsub.step32:
                opt = self.decide("backsub.step32", A.step32(opt.backsub_dtype))
            if opt.backsub.tangent:
                hooks = [
                    name
                    for name, hook in (
                        ("fold.lower_reads", opt.fold.lower_reads),
                        ("the precision boundaries", opt.precision_boundaries),
                    )
                    if hook is not None
                ]
                opt = self.decide("backsub.tangent", A.tangent_backsub(crossed, hooks))
        if opt.fold.pack_tile:
            opt = self.decide(
                "fold.pack_tile",
                A.pack_tile(
                    opt.schur.products,
                    [
                        opt.operation("linearize:" + str(k)).arithmetic
                        for k in range(len(node.factors))
                    ],
                    opt.fold.gradient_apart,
                    opt.fold.column_tile,
                ),
            )
        rows = [specs[g.buffer].shape[0] for gs in node.gathers for g in gs]
        if opt.fold.uniform_reads:
            why = fact(
                "fold.uniform_reads",
                self.subject(node.eliminate),
                A.uniform_reads(rows),
                "off",
            )
            opt = self.decide("fold.uniform_reads", why)
        if opt.fold.shared_tile:
            opt = self.decide(
                "fold.shared_tile",
                A.shared_tile(
                    opt.schur.products,
                    [
                        (
                            opt.operation("linearize:" + str(k)).dot
                            if opt.operations
                            else opt.observation_dot
                        )[0]
                        for k in range(len(node.factors))
                    ],
                ),
            )
        dots = [
            opt.operation("linearize:" + str(k)).dot
            if opt.operations
            else opt.observation_dot
            for k in range(len(node.factors))
        ]
        residual = A.residual_dot(
            opt.schur.products,
            dots,
            opt.fold.gradient_apart,
            opt.fold.column_tile,
            opt.solve.destination,
        )
        for name in A.TILES:
            if opt.get(name):
                opt = self.decide(name, residual)
        self.tests = dict.fromkeys(A.TILES, residual)
        # (an entry of a gather table is a row of the gathered field)
        if opt.fold.index32:
            why = A.below31("a gathered field's rows", max(rows, default=0))
            opt = self.decide(
                "fold.index32",
                fact("fold.index32", self.subject(node.eliminate), why, "off"),
            )
        if opt.tables.preserve_keys and not lay.batch.key.maps:
            # (a batch of a set a row has no key to keep: one class a distinct set)
            why = "the batch has no key whose order a class keeps"
            opt = self.decide(
                "tables.preserve_keys",
                fact("tables.preserve_keys", self.subject(node.eliminate), why, "off"),
            )
        spans = env.spans(port)
        tangent = [types.tangent(f.type) for f in lay.fields]
        sets = SetClasses(
            lay,
            spans,
            w,
            opt.tables.preserve_keys,
            tangent if opt.schur.compact_columns else None,
        )
        width, rank = sets.col.shape[1], sets.rank
        # (a row and its pivot's gradient column `width` where the kernel stores it:
        # `schur.class_operands`)
        pad = padded(width + (not opt.schur.compact_columns))
        col = np.full((len(sets.count), pad), -1, np.int64)
        col[:, :width] = sets.col
        for name in ("schur.normalize", "schur.vector_width", "schur.upstream"):
            if opt.get(name):
                opt = self.decide(name, A.scalar_pivot(d))
        small = np.zeros(spans[None], bool)
        for f, (first, cs) in ((f, v) for f, v in spans.items() if f is not None):
            if len(cs) <= opt.schur.vector_width:
                small[first : first + env.size(f.space) * len(cs)] = True
        vectors = (col >= 0) & small[col]
        if opt.schur.vector_width:
            opt = self.decide("schur.vector_width", A.uniform_vectors(vectors))
        vectors = (
            tuple(np.flatnonzero(vectors[0]).tolist()) if opt.schur.vector_width else ()
        )
        if opt.schur.ranges:
            opt = self.decide(
                "schur.ranges",
                A.walk(
                    d, opt.schur.normalize, vectors, opt.schur.upstream, opt.schur.tile
                ),
            )
        if opt.schur.scaled_rows and opt.backsub.owner:
            opt = self.decide(
                "schur.scaled_rows",
                A.scaled_rows(opt.backsub_dtype, opt.operation("schur").arithmetic),
            )
        opt = self.decide(
            "form.layout",
            A.class_major(opt.form.layout, bool(opt.schur.ranges), opt.backsub.owner),
            "class",
        )
        if opt.schur.vector_mask:
            opt = self.decide("schur.vector_mask", A.vector_mask(opt.form.layout))
        opt = self.decide(
            "schur.row_pad", A.row_pad(opt.schur.row_pad, opt.schur.vector_mask)
        )
        facts = SimpleNamespace(
            sets=sets,
            rank=rank,
            width=width,
            pad=pad,
            col=col,
            vectors=vectors,
            port=port,
            system=system,  # (the plan buffer its sums are, `eliminate`'s S holds)
        )
        # (the records an elimination was prepared with stay: `drop`)
        if not self.policy.sealed:
            self.policy.seal(
                RECORDS[record].asks[0] for record in RECORDS if opt.selects(record)
            )
        return opt, facts

    def settle(self, node, env, lay, w, d, n, facts):
        """The choices that read the elimination's tables, decided on their host arrays
        before any buffer, table or kernel is made. A fold's places determine
        the carried sums, then the cuts determine the cross address widths."""
        opt, sets, col = self.choices, facts.sets, facts.col
        # (the cross rows' entries: what the 32-bit addresses must reach)
        entries, sized = n * d * facts.pad, None
        # (class, position, lane) or (class, lane, position) cross rows, a class as wide
        # as its last retained position
        if opt.form.layout in ("classpos", "classrow"):
            last = np.where(col >= 0, np.arange(facts.pad), -1).max(1) + 1
            # (a row a multiple of four positions, its base too)
            if opt.form.layout == "classrow":
                last = (last + 3) // 4 * 4
            # (class-major: a position's lanes a multiple of four, or of the walk's
            # step: `schur.row_pad`)
            lanes4 = (
                sets.count
                if opt.form.layout == "classrow"
                else -(-sets.count // opt.schur.row_pad) * opt.schur.row_pad
            )
            sizes = lanes4 * last
            local = None  # (the declared rows' and a budget's: `cross_rows`)
            if sets.runs is None and self.budget is None:
                rows = segments.whole(sets.rows)
                local = np.empty(n, np.int64)
                local[rows] = np.arange(n) - sets.first[segments.at(sets.of, rows)]
            # (the stride of a lane inside its class)
            wide = last if opt.form.layout == "classrow" else np.ones_like(last)
            sized = SimpleNamespace(
                last=last,
                lanes4=lanes4,
                sizes=sizes,
                base=np.cumsum(sizes) - sizes,
                local=local,
                wide=wide,
            )
            entries = int(sizes.sum()) * d
        batch = self.products[node.pivots].out[0].port.batch
        slots = {(s.at, s.via): s for s in batch.slots}
        port, writers, folds = facts.port, [], []
        for k, f in enumerate(node.factors):
            t, direct = traced(f), node.direct[k]
            mine = next(i for i, x in enumerate(t.ins) if x.at.field is node.eliminate)
            via = t.ins[mine].at.path
            # (a factor that reads the pivot alone keeps no column)
            kept_rows = N.Rows(f, ()) if direct is None else direct.port
            cols = kept_rows.cols
            declared = sets.runs is not None
            lane = env.checked_inputs.lazy(via, forms=declared, ordered=declared)
            # (why each proof of the classes does not apply, EXPLAIN's)
            said = [] if opt.fold.edge_classes else ["edge classes: the choice is off"]
            compact = (
                edge_classes(env, kept_rows, port, lay, via, sets, w, self.memo, said)
                if opt.fold.edge_classes
                else None
            )
            # (each retained read's stores, whichever proof forms the classes: the
            # whole inventory `proved` reads, made for it alone; `declared` below)
            for i, _ in cols if opt.form.own == "proved" else ():
                writers.append(((k, i), (slots[t.ins[i].at, via], via, lane)))
            nc, obs = sum(len(cs) for _, cs in cols), env.size(f.space)

            def placed(at, via=via, lane=lane, t=t, cols=cols, compact=compact):
                """The places of the observations `at` (each class's first: no
                other is read)."""
                out = [
                    lay.place_at(slots[t.ins[i].at, via], at) * w
                    + slots[t.ins[i].at, via].comps.index(c)
                    for i, cs in (() if compact is not None else cols)
                    for c in cs
                ]
                place = np.stack(out, 1) if out else np.zeros((len(at), 0), np.int64)
                if opt.schur.compact_columns:
                    rows = segments.at(lane, at)
                    place = facts.rank[segments.at(sets.of, rows)[:, None], place]
                    # (unreachable: a place is a slot of one of its row's blocks, and
                    # the row's class holds a column at each, `SetClasses`)
                    assert (place >= 0).all()
                return place

            if opt.schur.compact_columns and compact is not None:
                keys, members, cp = compact
                compact = keys, members, facts.rank[keys[:, -1, None], cp]
                # (unreachable: as `placed`'s)
                assert (compact[2] >= 0).all()
            fixed = (
                None
                if node.fixed[k] is None
                else tuple(g.buffer.block[0] for g in node.fixed[k])
            )
            if compact is None:
                at = (env, kept_rows, port, lay, via, sets, self.memo, said)
                keyed = key_classes(*at)
                route = "rows" if keyed is None else "key runs"
                if keyed is None:
                    of = segments.at(sets.of, segments.whole(regular.held(lane)))
                    of = of[:, None]
                    keys, of = distinct(
                        np.concatenate([columns(env, kept_rows, port), of], 1)
                    )
                    keyed = keys, Members(of, len(keys))
                keys, signatures = keyed
            else:
                (keys, signatures), route = compact[:2], "edge classes"
            h = dict(f=f, cols=cols, mine=mine, fixed=fixed, k=k, n=obs, lane=lane)
            # A different column on the first row already rules out a fold.
            folded = []
            for j in range(nc):
                for i in range(j):
                    if len(keys) and keys[0, i] != keys[0, j]:
                        continue
                    if np.array_equal(keys[:, i], keys[:, j]):
                        folded.append((j, i))
                        break
            folded = tuple(folded)
            h["folded"] = fact(
                "folded", self.subject(node.eliminate, k), folded, "subset"
            )
            kept = nc
            if opt.fold.pack_tile and h["folded"]:  # (a folded column leaves the tile)
                opt = self.decide(
                    "fold.pack_tile",
                    A.pack_tile_order(label(f), [src for src, _ in h["folded"]], nc),
                )
                if opt.fold.pack_tile:
                    kept = h["kept"] = nc - len(h["folded"])
            dot = (
                opt.operation("linearize:" + str(k)).dot
                if opt.operations
                else opt.observation_dot
            )
            tests = A.fold_tests(self.tests, kept, dot)
            fold_facts = dict(free_columns=nc, kept_columns=kept)
            self.folds[f] = self.policy.fold(label(f), fold_facts, tests)
            fold = opt.having(self.folds[f]).fold
            for name in (
                "residual_dot",
                "cross_first",
                "live_tile",
                "split_tile",
                "keep_cost",
            ):
                h[name] = getattr(fold, name)
            pad = padded(kept + (not h["residual_dot"]))
            h["tile_kept"] = kept  # (the tile's kept columns: `fold.split_tile`)
            self.fold_facts[f] = fold_facts, pad
            if opt.fold.column_tile:
                ct, owner = opt.fold.column_tile, opt.fold.owner == "eliminated"
                opt = self.decide("fold.column_tile", A.fold_tile(ct, pad, owner))
            h["dcol"] = np.full((len(keys), pad), -1, np.int64)
            h["dcol"][:, :kept] = keys[:, :kept]
            # (made where read, a provider's `Made`: an owner fold's kernels read the
            # owner table's tiles)
            h["tile"] = signatures.tiles(self.rows(pad, "observation", len(t.rows), f))
            h["place"] = (
                compact[2]
                if compact is not None
                else placed(segments.at(signatures.rows, signatures.first))
            )
            h.update(pad=pad, rows=signatures.rows, signature_rows=len(keys))
            h["form"] = signatures.form  # (the rows, as their reader reads them)
            h["columns"] = keys[:, :nc]
            h["rowclass"] = keys[:, -1]  # (a signature's row class: its last key)
            h["edge_signature_proved"] = compact is not None
            h["classes"] = route  # (the prepare's fact: which proof formed them)
            # (the certificate that formed its classes: the writers' proof)
            h["proof"] = None if self.memo is None else self.memo.get((f, via))
            line = f"classes of {label(f)}: {route}"
            line += f" (not {'; not '.join(said)})" if said else ""
            self.buffers.settled.append((self.owner, line))
            # (each block's places are consecutive from its first column, in every
            # class)
            if opt.fold.affine_places:
                pl, src = h["place"], [s for s, cs in cols for _ in cs]
                opt = self.decide(
                    "fold.affine_places",
                    A.affine_places(
                        all(
                            (pl[:, j] - pl[:, src.index(s)] == j - src.index(s)).all()
                            for j, s in enumerate(src)
                        )
                    ),
                )
            folds.append(h)
        # Placement is known before choosing the cuts or their address widths.
        local, _, shared = windowed.sums(opt, len(folds))
        facts.single = {}
        if not shared and not opt.schur.compose:
            for k in local:
                if (pos := single(folds[k], col)) is not None:
                    facts.single[k] = pos
        windows = whole(n)
        if self.budget is not None:
            ordered = facts.sets.runs is not None or np.array_equal(
                facts.sets.rows, np.arange(n)
            )
            windowed.admit(self.budget, opt, d, ordered, opt.launch.shape)
            at = (opt, self.at, stored_dtype(opt, "E"), len(node.factors))
            mine = windowed.declaration(
                facts.sets, facts.col, facts.pad, *at, facts.single
            )
            change = ", or global sums" * bool(mine.carried)
            from dsolve.compiler.plan.select import SPARSE_MIN_COLUMNS

            lower = self.buffers.specs[facts.system].pattern
            large = lower is not None and lower.n >= SPARSE_MIN_COLUMNS
            count = (
                sets.count if large and mine.carried and not opt.schur.compose else None
            )
            plan = partial(_again, mine, change, opt, len(node.factors), count)
            windows = plan(self.budget)
            windows.again = plan
        size = int(sized.sizes.sum()) if sized is not None else 0
        # (under a budget an address reaches a window's cross rows, `windowed`)
        if windows.budget is not None:
            size = windows.entries[self.at + "E"]
            entries = size * d
            # All phases settle before either registry places their buffers.
            # The dry launch reads these same admitted sizes.
            key = ("cross sizes", self.at, stored_dtype(opt, "E"))
            facts.arena = (
                [] if self.phase_work is None else self.phase_work.setdefault(key, [])
            )
            facts.arena.append(size)
        # (class-local sums: a square a class)
        local = (
            len(col) * facts.pad**2
            if any(o.scope == "class" for _, o in opt.operations)
            else 0
        )
        if opt.fold.address32:
            fits = A.below31("the cross rows", entries)
            fits = fits or A.below31("the class-local sums", local)
            opt = self.decide(
                "fold.address32",
                fact("fold.address32", self.subject(node.eliminate), fits, "off"),
            )
        if opt.schur.address32:
            fits = A.walk32(opt.form.layout, size, n * 3)
            opt = self.decide(
                "schur.address32",
                fact("schur.walk32", self.subject(node.eliminate), fits, "off"),
            )
        # (the writers' stores: a declared class's runs' places, `regular.writers`,
        # else each observation's position)
        routes = all(h["proof"] is not None for h in folds)
        stores = [
            (name, run_places(lay, slot, via))
            for name, (slot, via, _) in writers
            if sets.runs is not None and routes
        ]
        writers = (
            [(name, regular.Places(at)) for name, at in stores]
            if stores and all(at is not None for _, at in stores)
            else [
                (
                    name,
                    segments.whole(regular.held(lane)) * facts.width
                    + np.asarray(lay.place(s)) * w,
                )
                for name, (s, _, lane) in writers
            ]
        )
        if regular.declared(lay.batch.key):  # (EXPLAIN's line: its kernels', `tell`)
            self.said = None, label(node.eliminate), sets.why, set()
        # (each factor's owner tables and its inputs' reads, on the host arrays, and
        # the member-major copies' choices)
        opt = self.choices
        for h in folds if opt.fold.owner == "eliminated" else ():
            f, k = h["f"], h["k"]
            f32 = opt.operation("linearize:" + str(k)).arithmetic == "f32"
            B = self.rows(h["pad"], "observation", len(traced(f).rows), f)
            at = (h["lane"], h["rows"], h["tile"], h["place"], n, B)
            via = f, traced(f).ins[h["mine"]].at.path  # (a memo's certificate)
            owner = self.hosts[f] = table(
                *at,
                h["folded"] if f32 else (),
                opt.fold.class_reads,
                subject=self.subject(node.eliminate, k, "fold"),
                certificate=None if self.memo is None else self.memo.get(via),
                memo=self.memo,
            )
            if why := A.owned_adds(opt.form.packed, owner["adds"]):
                refuse("form.packed", True, why, "run the elimination on another class")
            if h["split_tile"]:  # (the tile's stable columns and the others, residual)
                stable = sum(j < h["tile_kept"] for j in owner["stable"])
                others = h["tile_kept"] + 1 - stable
                at = h["residual_dot"], bool(opt.schur.compose)
                if why := A.split_halves(stable, others, *at):
                    h["split_tile"] = self.folds[f]["fold.split_tile"] = False
                    said = (False, "default, not applied: " + why)
                    self.policy.folds.setdefault(label(f), {})["fold.split_tile"] = said
            if sets.runs is not None and owner["runs"] is None:
                line = f"owner addresses of {label(f)}: tables (its owner runs are "
                line += "no ranges of the declared rows)"
                self.buffers.settled.append((self.owner, line))
            stored = node.stored[k] if opt.fold.hoists else ()
            h["reads"] = self.proved(owner, node.gathers[k], stored, node.fixed[k])
            if opt.fold.class_reads:
                repacks(self, h["reads"][0], node.gathers[k], owner)
                opt = self.choices
        return sized, folds, writers, windows

    def paired(self, node):
        """The kernel operands of a joint walk. The plan keeps its original ports."""
        if not self.choices.fold.pair_last:
            return node
        if node in self.pair_nodes:
            return self.pair_nodes[node]
        from dsolve.compiler.plan.trace import fold_pair

        fs = node.factors
        if isinstance(node, N.Evaluate):
            matches = [pair for pair in self.pairs if all(f in fs for f in pair)]
            if not matches:
                return node
            first, second = matches[0]
        else:
            from dsolve.compiler.plan.trace import observation_pairs

            matches = observation_pairs(node)
            if len(matches) != 1:
                refuse(
                    "fold.pair_last",
                    True,
                    "expected one compatible factor pair",
                    "use separate owner folds",
                )
            first, second = matches[0]
        i, last = fs.index(first), fs.index(second)
        if node.fixed[i] or node.fixed[last] or node.stored[last]:
            refuse("fold.pair_last", True, "incompatible fixed or hoisted pair reads")
        if (first, second) not in self.pairs:
            self.pairs[first, second] = fold_pair(first, second)
        pair = self.pairs[first, second]

        def join(seq, value):
            return tuple(value if k == i else x for k, x in enumerate(seq) if k != last)

        gs = dict(enumerate(node.gathers[i]))
        gs.update(zip(pair.indices, node.gathers[last]))
        values = dict(
            factors=join(fs, pair),
            gathers=join(node.gathers, tuple(gs[k] for k in range(len(gs)))),
            fixed=join(node.fixed, node.fixed[i]),
            stored=join(node.stored, node.stored[i]),
        )
        if isinstance(node, N.Linearize):
            # The packed tile keeps duplicate camera roles at the tail.
            primary, extra = (node.direct[k].port.cols for k in (i, last))
            cols = dict((pair.indices[j], cs) for j, cs in extra)
            for j, cs in primary:
                cols[j] = tuple(sorted(set(cols.get(j) or ()) | set(cs)))
            direct = replace(node.direct[i], port=N.Rows(pair, tuple(cols.items())))
            values["direct"] = join(node.direct, direct)
        self.pair_nodes[node] = replace(node, **values)
        return self.pair_nodes[node]

    def typed(self, node):
        """Enter the elimination `node`'s record (`structure` typed its folds)."""
        ops = self.records[node.pivots]
        self.policy.choices = replace(self.choices, operations=ops)

    def structure(self, node):
        """An elimination's admission: its record settled on the plan's facts
        (`specialize`, `settle`) and every refusal its prepare would make, before
        anything is made. -> what `eliminate` makes it from."""
        if node.pivots not in self.asm:
            why = "no assembly of the phase takes its products alone"
            change = "run the elimination on another implementation (Hints.use)"
            asked = f"Linearize+Products of {label(node.eliminate)}"
            raise Refused([Refusal("not_built", self.owner, asked, why, change)])
        env, p = self.env, self.products[node.pivots]
        batch = p.out[0].port.batch
        lay, d, n = (
            env.layout(batch),
            types.tangent(node.eliminate.type),
            env.size(node.eliminate.space),
        )
        w = max(len(slot.comps) for slot in batch.slots)
        self.at = self.prefix(node.eliminate)
        operands = self.paired(node)
        # (each elimination's folds typed by its own factors' roles)
        typed = self.measured.typed(roles(operands), self.templates)
        self.records[node.pivots] = typed.operations
        self.typed(node)
        self.precisions = {
            f: self.choices.operation("linearize:" + str(k))
            for k, f in enumerate(operands.factors)
        }
        # (a merit admitted before it read this elimination apart, `check`: the cover
        # put a dependent first)
        early = [x for x, ps in self.apart.items() if node.pivots in ps]
        if early:
            asked = f"Evaluate of {label(early[0].factors[0])} before its elimination"
            why = "it reads the owner tables the class's elimination builds, and the "
            why += "cover admits it first"
            change = "order the cover with each elimination before its dependents"
            raise Refused([Refusal("not_built", self.owner, asked, why, change)])
        if self.choices.schur.products == "destination":  # (the stored route)
            for hint in ("schur.point_products", "schur.compose"):
                if self.choices.get(hint):
                    refuse(hint, True, "needs class products")
            return ragged.structure(self, node, lay, d, n, w)
        node = self.paired(node)
        opt, facts = self.specialize(node, env, lay, d, n, w)
        # (a block-sparse reduced system: its entries and the merge's tables)
        at = (opt, len(node.factors), opt.launch.shape, facts.col)
        entries, dest = D.admit(self.buffers, self.asm.get(node.pivots), *at)
        sized, folds, writers, windows = self.settle(node, env, lay, w, d, n, facts)
        opt = self.choices
        for k, f in enumerate(node.factors):
            if self.precisions[f].class_local and self.precisions[f].scope != "class":
                why, name = "fp32 sums are class-local", f"linearize:{k}"
                refuse(f"operations[{name}].shared", "f32", why, "scope it by class")
        walk = opt.operation("schur")
        if walk.class_local and walk.scope != "class":
            why = "fp32 sums are class-local"
            refuse("operations[schur].shared", "f32", why, "scope it by class")
        if walk.dot[0] == "scalar":  # (the class walks are `tl.dot`s)
            refuse("operations[schur].dot", walk.dot, "no scalar form", 'set "ieee"')
        compact = opt.schur.compact_columns or opt.schur.normalize
        column_tiled(opt.schur.column_tile, compact, facts.vectors, facts.pad)
        self.rows(facts.pad, "schur", 2 * d)  # (refused past the shared memory)
        # (the fold's fp32 input tables: each factor's arithmetic as `eliminate` hands
        # it to its kernels)
        for k, _ in enumerate(node.factors):
            if opt.fold.inputs32:
                why = A.inputs32(
                    self.arithmetic(k), opt.precision_boundaries is not None
                )
                opt = self.decide("fold.inputs32", why)
        if opt.schur.compose:

            def require(condition, reason):
                if not condition:
                    refuse("schur.compose", True, reason)

            compose_precision(opt, len(folds))
            edge = folds[0]
            require(
                len(folds) <= 2
                and opt.fold.owner == "eliminated"
                and opt.fold.class_reads
                and opt.backsub.owner
                and opt.schur.products == "class",
                "needs a member walk over one observation and at most one point prior",
            )
            require(
                opt.operation("linearize:0").class_local
                and walk.class_local
                and options("linearize", opt).fp_fusion
                == options("inverse", opt).fp_fusion
                and not opt.fold.column_tile
                and opt.solve.destination == "dense",
                "needs class-local dense dot products with one direct fold",
            )
            owner = self.hosts[edge["f"]]
            sig = owner["signatures"]
            classes = edge["rowclass"][np.maximum(sig, 0)]
            require(
                (sig[:, 0] >= 0).all()
                and ((classes == classes[:, :1]) | (sig < 0)).all()
                and (owner["members"] > 0).all(),
                "a source must cover every point in one product class",
            )
            facts.prior_places = None
            if len(folds) == 2:
                prior = folds[1]
                po = self.hosts[prior["f"]]
                require(
                    po["bound"] == 1
                    and prior["n"] == n
                    and np.array_equal(segments.at(prior["lane"]), np.arange(n))
                    and not prior["fixed"]
                    and not node.stored[1]
                    and len(prior["cols"]) == 1
                    and len(prior["cols"][0][1]) == 1
                    and opt.operation("linearize:1").dot[0] == "scalar"
                    and not opt.operation("linearize:1").class_local,
                    "needs one scalar prior at each point with one retained column",
                )
                of = segments.at(owner["facts"][1])
                ids = po["signatures"][segments.at(po["facts"][1]), 0]
                bound = np.zeros(len(sig), dtype=np.int64)
                bound[of] = ids
                require(
                    np.array_equal(bound[of], ids), "a source spans prior signatures"
                )
                facts.prior_places = np.column_stack(
                    (prior["place"][bound, 0], prior["columns"][bound, 0])
                )
        if opt.schur.point_products or opt.schur.compose:
            hint = "schur.compose" if opt.schur.compose else "schur.point_products"
            if (
                d != 1
                or not opt.schur.normalize
                or opt.schur.upstream
                or opt.schur.column_tile
                or opt.schur.products != "class"
                or not opt.schur.compact_columns
                or opt.form.solve != "inverse"
                or node.stages
                or self.budget is not None
            ):
                refuse(
                    hint,
                    True,
                    "needs complete compact normalized scalar class rows in one window",
                )
            if (
                opt.operation("pivot").arithmetic != opt.operation("schur").arithmetic
                or options("inverse", opt).fp_fusion
                != options("class schur", opt).fp_fusion
            ):
                refuse(
                    hint,
                    True,
                    "needs matching pivot and Schur arithmetic and FMA settings",
                )
            if not opt.schur.compose and facts.pad > 256:
                refuse(
                    hint,
                    True,
                    "the private square exceeds 256 columns",
                )
        cross = self.cross_rows(facts, sized, windows) if sized is not None else None
        # (a window's tiles: a range of them, cut where the window changes)
        output, _, walking, size = self.walk_tiles(facts, d)
        tiles = windows.split(facts.sets.tiles(size))
        if walking and opt.schur.live:
            facts.live = _live_tiles(facts.col, output, *tiles)
        facts.cross, facts.tiles = cross, tiles  # (what `eliminate` makes them from)
        # (the class-position rows address a walk tile's base in units of four)
        if opt.form.layout == "classpos":
            tl = tiles[0]
            at = segments.at(facts.sets.rows, tl[:, 1])
            if (segments.at(cross[0], at) % 4).any():
                why = "the class-position rows address a walk tile's base in units of "
                why += "four (EWalk), and a class's second tile starts off four"
                change = "set schur.rows to 4 or more, or form.layout to class"
                asked = (
                    f"class Schur tiles of {size} rows (schur.rows {opt.schur.rows})"
                )
                raise Refused([Refusal("not_built", self.owner, asked, why, change)])
        at = (lay, d, n, w, facts, windows, sized, folds, writers)
        return *at, self.precisions, entries, dest

    def eliminate(self, node):
        if self.choices.schur.products == "destination":  # (the stored route)
            return ragged.eliminate(self, node)
        env, p = self.env, self.products[node.pivots]
        at = self.admitted[node]
        self.typed(node)
        node = self.paired(node)
        lay, d, n, w, facts, windows, sized, folds, writers = at[:9]
        self.precisions, entries, dest = at[9:]
        self.at = self.prefix(node.eliminate)
        if windows.budget is not None:  # (its admission's, entered)
            self.buffers.enter_windows(self.owner, windows)
        opt = self.choices

        def stored(port):
            return stored_dtype(opt, port)

        composed = opt.schur.compose
        inverse = (
            FOLD if composed else WALK if opt.schur.point_products else ("inverse",)
        )

        ports = PIVOT
        if composed:
            ports = PIVOT | {"Own": (BACK, FOLD), "P": (BACK + HOST, FOLD)}
        elif opt.schur.point_products:
            # The normalized dot reads the forwarded P. A member-walk backsub
            # rebuilds E dx and reads Own/P. A stored backsub also reads E/Inv.
            back = BACK if opt.backsub.owner else G.LANES
            stored_back = () if opt.backsub.owner else back
            ports = {
                "Own": (WALK + back, FOLD),
                "P": (back, WALK),
                "Inv": (stored_back, WALK),
                "E": (WALK + stored_back, FOLD),
            }

        def alloc(port, *shape):
            phase = None if port == "E" else ()
            return self.own(port, shape, *ports[port], stored(port), phase=phase)

        walk = None
        if (
            not (opt.schur.point_products or composed)
            and d == 1
            and self.form.solve == "inverse"
            and opt.schur.scaled_rows
            and opt.backsub.owner
            and stored("Inv") == stored("P") == "float32"
        ):
            import torch

            # The inverse and scaled pivots are consumed by the window walk
            # inside linearize. Backsub reads Own and P. Stop and retract may
            # therefore use this scratch through the ordinary launch pool.
            self.walk_fields.add(node.eliminate)
            # (Triton specializes a pointer on 16-byte alignment, so each part
            # starts at a multiple of 16 bytes for every n: the binaries a class
            # makes at its compile are every scene's)
            m = -(-n // 4) * 4
            work = self.scratch("walk", (2 * m,), "linearize")
            inv, scaled = work[m:].view(torch.float32)[: 2 * m].split(m)
            walk = work[:n], inv[:n].view(1, 1, n), scaled[:n]

        # The composed cover owns the sole pivot-window reduction. Private
        # point flags have no backsub, solve, stage or inverse reader here.
        window_ok = refused = None
        if composed == "gluon":
            window_ok = self.own("window ok", (1,), HOST, FOLD, "int32", phase=())
        if composed == "gluon" and opt.schur.recover:  # (`PlanStages.refusals`)
            refused = self.own(RECOVER_REFUSED, (1,), HOST, FOLD, "int32", phase=())
        width = w * lay.block.shape[1]
        a = dict(
            d=d,
            n=n,
            w=w,
            width=width,
            W=width,
            lay=lay,
            product=p,
            field=node.eliminate,
            reductions=(),  # the composed cover sets its own (below)
            own=alloc("Own", n, d, d + 1),
            P=alloc("P", n, d, d + 2),
            walk=walk,
            window_ok=window_ok,
            recover_refused=refused,
            ok=window_ok
            if window_ok is not None and not opt.schur.keep_point_flags
            else walk[0]
            if walk
            else self.own("ok", (n,), HOST, inverse, phase=()),
            mu=self.own("mu", (1,), inverse, HOST),
            inv=walk[1]
            if walk
            else None
            if self.form.solve == "sqrt"
            or composed
            or (opt.schur.point_products and opt.backsub.owner)
            else alloc("Inv", d, d, n),
            F=self.own("F", (n, factor_rows(d)), WALK, ("inverse",))
            if self.form.solve == "sqrt"
            else None,
        )
        index = "int32" if self.form.index == "i32" else "int64"
        host = (
            opt.tables.host and opt.fold.class_reads and opt.fold.owner == "eliminated"
        )
        asm = self.asm[node.pivots]
        port = asm.system.port
        spans = env.spans(port)
        R = spans[None]
        sums = dict(readers=("assemble",), writers=FOLD + WALK + MERGE)
        shape = (R, R) if entries is None else (entries,)
        part = not self.assembles(asm) or len(asm.products) > 1
        S = self.own("S", shape, **sums, holds=None if part else facts.system)
        a.update(asm=asm, R=R, port=port, S=S, layout={})
        a["dest"] = D.arguments(
            lambda k, v: self.table(
                k, v, MERGE, "int32" if k == "BlockOffset" else "int64"
            ),
            dest,
        )
        sets, col, pad, vectors = facts.sets, facts.col, facts.pad, facts.vectors
        again = _Again(windows, None, len(sets.count))
        if windows.again is not None:  # (the walk tiles before the split, a count's)
            again.walk = sets.tiles(self.walk_tiles(facts, d)[3])
        width = a["width"] = facts.width
        if facts.rank is not None:
            a["rank"] = facts.rank
        a["output_tile"], a["schur_B"], walk, _ = self.walk_tiles(facts, d)
        declared = sets.runs is not None and a["output_tile"] and walk
        runs = (
            windows.budget is not None
            and declared
            and not composed
            and not opt.schur.point_products
            and opt.fold.class_reads
        )
        counts = sets.count
        if runs:
            # Both partitions are ordered. Owners may omit empty row classes,
            # so compare their counts and index the fold bases in owner order.
            owners = [self.hosts[h["f"]]["runs"] for h in folds]
            if owners and owners[0] is not None and len(owners[0].n) != len(counts):
                counts = counts[counts > 0]
            runs = all(r is not None and np.array_equal(r.n, counts) for r in owners)
        a.update(
            pad=pad,
            W=pad,
            set_of=sets.of,  # (a host reader's, `segments.at`)
            host_col=col,
            col=self.table("col", col, WALK),
            cls=None if runs else self.table("cls", sets.of, WALK + BACK),
            rows=None if runs else self.table("rows", sets.rows, WALK),
            raw=self.own("raw", (R,), **sums),
            diag=self.own("diag", (R,), **sums),
            V=self.own("V", (R,), **sums),
        )
        if part:  # (its gradient raw + V, `launch.contract`)
            a["G"] = self.own("G", (R,), HOST, HOST)
        if sized is not None:  # (`structure`'s cross rows, whole or a window's)
            base, wide, last = sized.base, sized.wide, sized.last
            eat, en, count, e_size = facts.cross
            cells = again.of(_Again(windows, None, len(counts)).cells)
            # (its entries a window's: their width under another budget's, `_narrowed`)
            at = (sets, last, self.choices.schur.row_pad, self.at + "E")
            eat_at = cells if runs else again.of(lambda w, size=eat.size: size)
            eat_at = eat_at and (*eat_at, lambda w, at=at: _cross_bounds(*at, w, runs))
            if runs:
                stride = lambda w, at=at: _cross_bounds(*at, w, stride=True)
                en_at = cells and (*cells, stride)
                base_at, lanes = windowed.bases(windows, sets, eat, en)
                if len(counts) != len(sets.count):
                    live = np.flatnonzero(sets.count)
                    base_at, lanes = base_at.take(live, 1), lanes.take(live, 1)
                # Both the intercept + row and position * stride feed the E address.
                reach = max(e_size, eat.bounds()[1] + 1)
                a["bases"] = dict(
                    EBase=self.table("EBase", base_at, FOLD, again=eat_at, reach=reach),
                    ENc=self.table("ENc", lanes, FOLD, again=en_at, reach=e_size),
                )
            cells = (
                again.of(again.cells) if len(count) == again.cells(windows) else None
            )
            a.update(
                EAt=None if runs else self.table("EAt", eat, FOLD + WALK, again=eat_at),
                EN=None if runs else self.table("EN", en, FOLD),
                EOff=self.table("EOff", base - sets.first * wide, WALK),
                ECount=self.table("ECount", count, WALK, again=cells),
                e_size=e_size,
                last=last,
            )
        a["windows"] = windows
        tl, a["tile_at"] = facts.tiles  # (`structure`'s, split by the windows)
        # Ordered tiles supply both class and row, including the pivot stride.
        rows = max(n * 3, len(col) * pad) if declared else 0
        a["tile"] = self.table("tile", tl, WALK, again=again.of(again.tile), reach=rows)
        dot = opt.operation("schur").dot if opt.operations else opt.schur_dot
        major_ = opt.form.layout in ("classpos", "classrow") and opt.form.layout[5:]
        # Tile base and class lane stride are derived in units of four.
        # (the declared rows' walk, `schur_walk`, computes them: no other kernel)
        kinds = {"Rows": regular.ADDRESS["Rows"]} if declared else {}
        if major_ == "pos" and kinds and windows.budget is None:  # (a declared
            # tile's base: its class's plus its first row)
            kinds["EAt"] = regular.ADDRESS["EAt"]
            a["WBase"] = self.table(
                "WBase", sized.base - sets.first, WALK, reach=e_size
            )
        elif major_ == "pos":
            tb = segments.at(eat, segments.at(sets.rows, tl[:, 1]))
            # (admitted: `structure` refuses these bases off four)
            assert (tb % 4 == 0).all()
            a["EWalk"] = self.table("EWalk", tb // 4, WALK, again=again.of(again.rows))
        a["walk_kinds"] = kinds
        if walk and opt.schur.live:
            live, a["live_at"], again.pairs = facts.live
            a["live"] = self.table("live", live, WALK, again=again.of(again.live))
        vmask = opt.schur.vector_mask * (1 + (opt.schur.row_pad % a["schur_B"] == 0))
        compact = opt.schur.compact_columns or opt.schur.normalize
        output_tile = 0 if opt.schur.point_products else a["output_tile"]
        at = (compact, opt.schur.column_tile, output_tile, walk, major_)
        point = None
        if opt.schur.point_products or composed:
            point = PointOwner(
                env.solver,
                node.eliminate in env.damped,
                opt.form,
                f"f{8 * a['own'].element_size()}",
                f"f{8 * a['P'].element_size()}",
                a["inv"] is not None,
                a["output_tile"],
                bool(a["output_tile"] and opt.schur.ranges),
                opt.schur.lean * (1 + opt.schur.scaled_rows)
                if a["output_tile"] and opt.schur.ranges
                else 0,
            )
        a["class"] = a.get("class") or self.built(
            "class schur",
            schur_class,
            d,
            *class_operands(width, pad, *at),
            dot,
            opt.operation("schur"),
            compact,
            vectors,
            opt.schur.normalize,
            opt.schur.upstream,
            output_tile,
            walk,
            major_,
            opt.schur.rows_outer,
            opt.schur.lean * (1 + opt.schur.scaled_rows),
            vmask,
            opt.schur.fold_once,
            opt.schur.live,
            opt.schur.address32,
            enabled=not composed,
            storage=opt.partial_dtype,
            column_tile=opt.schur.column_tile,
            rows=a["walk_kinds"],
            **({"point": point} if point else {}),
        )
        a["schur_sums"] = opt.operation("schur").class_local
        if composed:
            a["E"] = None
        elif sized is None:
            a["E"] = alloc("E", n, d, a["W"])
        else:
            shape, dtype = (a["e_size"],), stored("E")
            # The dry registry for admission runs this same placement.
            key = None
            if (
                self.phase_work is not None
                and windows.budget is None
                and major_ == "pos"
                and opt.fold.plain_stores
                and complete_cross(
                    facts, folds, self.hosts, env.checked_inputs.runs(lay.batch.key)[0]
                )
            ):
                # The walk masks absent columns, but may read whole padded lanes.
                # Keep those lanes zero in every phase sharing this allocation.
                key = tuple(zip(sized.last, sized.lanes4, sets.count))
            if windows.budget is None:
                a["E"] = self.own("E", shape, *ports["E"], dtype, phase=key)
            else:
                a["shared_cross"] = len(facts.arena) > 1
                capacity = max(facts.arena) if a["shared_cross"] else None
                a["E"] = self.held(windows, "E", shape, *ports["E"], dtype, capacity)
        a["factors"], at = [], 0
        for h in folds:
            k, f = h["k"], h["f"]
            self.at = self.prefix(node.eliminate) + f"{k}."
            # (the lane and the rows as forms where they are: read by `segments.at`)
            via = traced(f).ins[h["mine"]].at.path
            ordered = sets.runs is not None
            lane = self.env.checked_inputs.lazy(via, forms=True, ordered=ordered)
            x = dict(
                f=f,
                cols=h["cols"],
                mine=h["mine"],
                fixed=h["fixed"],
                k=k,
                n=h["n"],
                at=at,
                lane=self.table("lane", lane, FOLD, index, host, forms=True),
            )
            x["storage"] = dict(
                Own=opt.partial_dtype,
                E=opt.partial_dtype,
                Direct=opt.direct_dtype(f) if opt.direct_dtype else opt.partial_dtype,
            )
            x["folded"] = h["folded"]
            if "kept" in h:
                x["kept"] = h["kept"]
            for name in (
                "residual_dot",
                "cross_first",
                "live_tile",
                "split_tile",
                "keep_cost",
            ):
                x[name] = h[name]
            x.update(
                pad=h["pad"],
                dcol=self.table("dcol", h["dcol"], FOLD),
                host_place=h["place"],
                place=self.table("place", h["place"], FOLD),
                rows=self.table("rows", h["form"], FOLD, host=host, forms=True),
                tile=h["tile"]  # (an owner fold's: none of its kernels reads them)
                if opt.fold.owner == "eliminated"
                else self.table("tile", segments.at(h["tile"]), FOLD),
                signature_rows=h["signature_rows"],
                rowclass=h["rowclass"],
                edge_signature_proved=h["edge_signature_proved"],
                classes=h["classes"],
            )
            if k in facts.single:
                x["merge"] = D.single(
                    lambda key, v: self.table(key, v, MERGE), facts.single[k], col, dest
                )
            a["factors"].append(x)
            at += h["n"]
        owned = proved(writers) if opt.form.own == "proved" else set()
        a["clear"] = ["own"] + ([] if writers and len(owned) == len(writers) else ["E"])
        a["clear"] += ["E", "S", "raw", "diag", "V"]
        # (the walk's class-local sums: its kernel adds into them)
        a["clear"] += ["schur_S", "schur_V"] if a["schur_sums"] else []
        for x, h in zip(a["factors"], folds, strict=True):
            self.at = self.prefix(node.eliminate) + f"{x['k']}."
            precision = opt.operation("linearize:" + str(x["k"]))
            x["shared"] = ("S", "raw", "diag") if precision.class_local else ()
            f, cols, mine, fixed = (x[k] for k in ("f", "cols", "mine", "fixed"))
            opts = self.fold_options(node, x, owned)
            x["back_opts"] = opts  # (the back-substitution's: those of the fold alone)
            if precision.arithmetic == "f32":
                opts["folded"] = x["folded"]
            met = meets(h["dcol"], opts["folded"] if "folded" in opts else ())
            opts["meets"] = fact(
                "meets", self.subject(node.eliminate, x["k"]), met, "superset"
            )  # (checked per class)
            if x.get("kept"):
                opts["kept"] = x["kept"]
            opts.update(residual_dot=x["residual_dot"], cross_first=x["cross_first"])
            if opt.fold.shared_tile:
                opts.update(one_tile=True, live_tile=x["live_tile"])
                opts.update(split_tile=x["split_tile"])
            if opt.fold.owner == "eliminated":
                B = self.rows(x["pad"], "observation", len(traced(f).rows), f)
                owner = dict(self.hosts[f])  # (split by the windows)
                rows = owner["rows"] if owner["runs"] is None else None  # (identity)
                x["pieces"] = _Pieces(owner["tile"], rows)
                split = self.owner_split(f, a["windows"], owner["tile"], rows)
                owner["tile"], x["tile_at"] = split
                pieces = again.of(x["pieces"].tiles)
                # (every position an edge class writes lies inside its row class)
                if "last" in a and cols:
                    # (unreachable: the row class holds a column at every place, as
                    # above, and `last` is one past its last held column)
                    assert (h["place"].max(1) < a["last"][h["rowclass"]]).all()
                opts["add_cross"] = cross_additions(f, cols, a["factors"][: x["k"]])
                opts["owner"] = Owner(
                    owner["stable"], owner["ignored"], adds=owner["adds"]
                )
                if runs:
                    owner["rows"] = None
                # A member row can fit even when its component offset does not.
                inputs = (self.buffers.specs[g.buffer] for g in node.gathers[x["k"]])
                reach = max(3 * n, h["n"], *(math.prod(b.shape) for b in inputs))
                tile = dict(again=pieces, reach=reach if declared else 0)
                x["owner"] = {
                    k: self.table(
                        "owner." + k, v, OWNER, **(tile if k == "tile" else {})
                    )
                    if isinstance(v, np.ndarray) or segments.form_of(v) is not None
                    else v
                    for k, v in owner.items()
                }
                if opt.fold.class_reads:
                    # Each placement edits its own read kinds and tables.
                    kinds, tabs = map(dict, h["reads"])
                    bases = (
                        regular.cross_bases(owner["runs"], sets, sized)
                        if owner["runs"] is not None
                        and sets.runs is not None
                        and major_ == "pos"
                        and windows.budget is None
                        else None
                    )
                    if bases is not None:  # (a class's base plus the row: ADDRESS)
                        tabs["EBase"], tabs["ENc"] = bases
                        kinds["EAt"] = regular.ADDRESS["EAt"]
                    if runs:
                        kinds["EAt"] = regular.ADDRESS["EAt"]
                    major(self, kinds, tabs, node.gathers[x["k"]], owner, self.memo)
                    opt = self.choices
                    # (the folds are the only writers of their rows, so they store and
                    # nothing is cleared. Several factors on the pivot: the first stores
                    # the pivot rows, a later one adds to them and stores its own cross
                    # entries: "cross". A fold that adds at a place: E cleared)
                    partial = self.partial[node.pivots]
                    first = x is a["factors"][0] and f not in partial
                    plain = opt.fold.plain_stores and (first or "cross")
                    adds = any(self.hosts[y["f"]]["adds"] for y in a["factors"])
                    if plain is True:
                        a["clear"] = [
                            key
                            for key in a["clear"]
                            if key not in ("own",) + ("E",) * (not adds)
                        ]
                    if (opts["add_cross"] or partial) and "E" not in a["clear"]:
                        a["clear"].append("E")  # (an entry a fold may leave out)
                    opts["owner"] = replace(
                        opts["owner"], kinds=kinds, affine=owner["affine"], plain=plain
                    )
                    x["read_kinds"] = kinds
                    x["owner"]["reads"] = {
                        # (the owned back-substitution reads the fold's rows)
                        name: self.table(
                            "reads." + name,
                            v,
                            FOLD + BACK,
                            reach=e_size if name in ("EBase", "ENc") else 0,
                        )
                        if isinstance(v, np.ndarray) or segments.form_of(v) is not None
                        else v
                        for name, v in tabs.items()
                    }
                self.owners[f] = x["owner"] | dict(
                    block=B, factor=dict(f=f, k=x["k"], mine=mine)
                )
            ct = opt.fold.column_tile
            if composed and x["k"]:
                continue
            if composed:
                prior = ()
                if facts.prior_places is not None:
                    pf = folds[1]
                    prior = (
                        (pf["f"], pf["cols"], pf["mine"]),
                        opt.operation("linearize:1"),
                    )
                    x["prior_places"] = self.table(
                        "prior places", facts.prior_places, FOLD
                    )
                opts = dict(
                    opts,
                    compose=ObservationProducts(
                        point,
                        pad,
                        dot,
                        prior,
                        vectors,
                        vector_reassociate=opt.schur.vector_reassociate,
                        prior_reassociate=opt.schur.prior_reassociate,
                        cost_reassociate=opt.schur.cost_reassociate,
                        checked_rounding=opt.schur.checked_rounding,
                        recover_tolerance=opt.schur.recover_tolerance,
                        recover_guard=opt.schur.recover_guard,
                        recover_fp32=opt.schur.recover_fp32,
                        window_verdict=window_ok is not None,
                        point_flags=window_ok is None or opt.schur.keep_point_flags,
                        split_costs=tuple(
                            p
                            for p, y in zip(("Cost", "PriorCost"), folds)
                            if window_ok is not None and not y["keep_cost"]
                        ),
                    ),
                    name="gen_observation_products",
                )
            if composed:
                a["reductions"] = opts["compose"].reductions
            x["fns"] = (
                self.placed_observations(
                    node,
                    x,
                    opts,
                    owner,
                    h["place"],
                    facts.prior_places,
                    fixed,
                    h["dcol"],
                )
                if composed == "gluon"
                else [
                    self.observation(
                        "linearize tile",
                        node,
                        x,
                        cols,
                        mine,
                        fixed_widths=fixed,
                        class_tile=(lo, hi, ct),
                        **opts,
                    )
                    for lo in range(0, x["pad"], ct)
                    for hi in range(0, x["pad"], ct)
                ]
                if ct
                else [
                    self.observation(
                        "linearize",
                        node,
                        x,
                        cols,
                        mine,
                        fixed_widths=fixed,
                        **opts,
                    )
                ]
            )
            x["fn"], x["opts"] = x["fns"][0], opts
            self.narrow(node, x["k"], x["fns"])
        self.at = self.prefix(node.eliminate)
        # Each share of cost and its recount under another budget's windows.
        shares = [
            (len(x["owner"]["tile"]), x["pieces"].count)
            if "owner" in x
            else (len(x["tile"]), None)
            if opt.operation("linearize:" + str(x["k"])).partial == "f32"
            else (x["n"], None)
            for x in a["factors"]
        ]
        if composed:
            shares = [shares[0]] * len(shares)
            if composed == "gluon":
                split_size = sum(
                    math.prod(grid) for grid, _ in a["factors"][0]["split"]
                )
                shares = [
                    share if f["keep_cost"] else (split_size, None)
                    for share, f in zip(shares, a["factors"])
                ]
            a["clear"] = [key for key in a["clear"] if key not in ("own", "E")]
            if len(folds) == 2:
                offset = len(traced(folds[0]["f"]).ins)
                f, prior = a["factors"]
                prior["names"] = self.narrow(node, 1, f["fns"], offset)
        sizes = tuple(n for n, _ in shares)
        cost = again.of(lambda w: sum(c(w) if c else n for n, c in shares))
        a["cost"] = self.own("cost", (sum(sizes),), HOST, FOLD, phase=sizes, again=cost)
        at = 0
        for x, size in zip(a["factors"], sizes):
            x["cost"] = a["cost"][at : at + size]
            at += size
        a["inverse"] = (
            None
            if point
            else self.built(
                "inverse",
                pivot_kernel,
                d,
                env.solver,
                node.eliminate in env.damped,
                opt.form,
                not opt.schur.compact_columns,
                opt.operation("pivot"),
                normpad=a["W"] if opt.schur.upstream else 0,
                storage=opt.partial_dtype,
                arithmetic=None if opt.operations else opt.pivot_dtype,
                raw=bool(node.stages),
                scale_type=f"f{8 * a['own'].element_size()}",
            )
        )
        if node.stages:  # (a row-form stage's buffers)
            L.make(self, node, a)
        if opt.schur.upstream:
            dtype = str(a["E"].dtype).removeprefix("torch.")
            a["NormE"] = self.own("NormE", a["E"].shape, WALK, ("inverse",), dtype)
        if windows.budget is not None:
            a["slots"], a["flush"] = windowed.chunks(windows, sets.count)
        self.sums(a)
        self.data[node.pivots] = a
        return a

    def sums(self, a):
        """The class-local sums of the class-scoped folds and walk: a square a class,
        the addresses of each launch's classes (`scope`: a factor's fold, the walk)
        and the merges that add them. A kernel is class work, which two factors may
        share: the addresses are bound by the launch, never by the kernel."""
        Q = a["W"]
        classes = len(a["col"])
        slots = a.get("slots") or classes
        square = classes * Q**2
        col = a["host_col"]
        local = np.where(col >= 0, np.arange(Q), -1)

        def alloc(name, square=False, shared="f32", q=Q):
            shape = (slots, q, q) if square else (slots, q)
            at = (
                a["windows"],
                name,
                shape,
                MERGE,
                FOLD + WALK,
                shared.replace("f", "float"),
            )
            return self.held(*at)

        merges, a["scope"] = [], {}
        for f in a["factors"]:
            f["scope"] = {}
            if not f["shared"]:
                f["shared"] = {}  # (no sums of its own: it adds into the class's)
                continue
            self.at = self.prefix(a["field"]) + f"{f['k']}."
            dtype = self.precisions[f["f"]].shared
            q = 1 if "merge" in f else Q
            f["shared"] = {k: alloc("sum" + k, k == "S", dtype, q) for k in f["shared"]}
            sources = f["rowclass"]  # (a signature's: each has members, so a tile)
            if slots < classes:
                sources = sources % slots
            # (`fold.pack_tile`: the columns the tile keeps)
            place = f["host_place"][:, : f.get("kept")]
            cols = np.full(f["dcol"].shape, -1, np.int64)
            cols[:, : place.shape[1]] = 0 if "merge" in f else place
            # (unreachable: a fold with class-local sums is class-scoped (`structure`),
            # and `settle` decided fold.address32 on len(col) * pad * pad, its bound)
            assert (
                not self.choices.fold.address32
                or (int(sources.max(initial=-1)) + 1) * q * q < 2**31
            ), "index32: the class-local sums exceed 2^31 entries"
            f["scope"] = dict(
                Source=self.table("Source", sources, FOLD, reach=classes * q * q),
                R=q,
                DCol=self.table("DCol", cols, FOLD),
            )
            merges.append((tuple(k for k in f["shared"] if k != "S"), dtype))
        self.at = self.prefix(a["field"])
        shared = [f["shared"] for f in a["factors"] if f["shared"]]
        share = (
            a["schur_sums"]
            and self.choices.storage.shared_lifetimes
            and not self.choices.schur.compose
        )
        if share and len(shared) != 1:
            self.policy.notes["storage.shared_lifetimes"] = (
                "the class sums keep their own storage: " + A.shared_sums(len(shared))
            )
        # (the walk's sums in the fold's storage: one window, `windowed.several`)
        if share and windowed.sums(self.choices, len(a["factors"]))[2]:
            a["schur_S"], a["schur_V"] = shared[0]["S"], shared[0]["raw"]
            a["sums_shared"] = True
        elif a["schur_sums"]:
            a["schur_S"], a["schur_V"] = alloc("sumS", True), alloc("sumV")
        if "schur_S" in a:
            indices = np.arange(classes)
            if slots < classes:
                indices %= slots
            a["scope"] = dict(
                Source=self.table("Source", indices, WALK, reach=square),
                R=Q,
                Col=self.table(
                    "Local", local, FOLD if self.choices.schur.compose else WALK
                ),
            )
            merges.append((("V",), "f32"))
        # (by the sums each adds: a launch merges a part by its keys)
        lower = bool(a["dest"])
        wide = not fits32(0, square)
        a["merges"] = {
            (k, t): self.built("class merge", merge_ir, k, lower, shared=t, wide=wide)
            for k, t in merges
        }
        if self.choices.schur.compose and len(shared) == 1 and a["schur_sums"]:
            keys = tuple(k for k in shared[0] if k != "S") + ("V",)
            a["merged"] = self.built(
                "class merge", merge_ir, keys, lower, True, wide=wide
            )

    def refresh(self, node):
        env, port = self.env, node.out.buffer.port
        trace = traced(port.factor)
        live = {
            n.val
            for n in ex.toposort(ex.strip_implicit(list(port.nodes)))
            if n.op == "in"
        }
        active = [
            i for i, x in enumerate(trace.ins) if any(s.val in live for s in x.value)
        ]
        rows = env.checked_inputs.representatives  # (as forms: `take`'s)
        dest, first = rows(node.out.path, self.memo, forms=True)
        runs, strides = self.budget is not None, dict(N=len(dest))

        def index(name, values, buffer):
            reach = math.prod(self.buffers.specs[buffer].shape)
            if runs:
                values, span, step = regular.strides(values)
                strides["Span" + name], strides["Step" + name] = span, step
            return self.table(name, values, ("refresh",), reach=reach)

        take = env.checked_inputs.take
        reads = [
            (i, g, index(f"I{i}", take(g.path, first, self.memo), g.buffer))
            for i, g in enumerate(node.gathers)
            if i in active
        ]
        precision = self.choices.operation("refresh")
        # (the memo: the inputs but the data rows, compared before the rows run)
        same = gen_stages.compared(node.gathers, active, N.DataRows)
        specs = [self.buffers.specs[node.gathers[i].buffer] for i in same]
        life = self.buffers.specs[node.out.buffer].lifetime
        words = sum(map(gen_stages.words, specs))
        layout = dict(runs=runs, wide=not fits32(0, len(dest)))
        fn = self.built("refresh", refresh_ir, port, active, precision, **layout)
        if memo := gen_stages.memoized(life, specs):  # (built at every size: a class's)
            guarded = self.built(
                "refresh", refresh_ir, port, active, precision, memo=True, **layout
            )
            # (its state made at every size too, launched where it compares: else
            # main's kernel)
            launched = gen_stages.compares(words, len(dest))
            kernel = self.built("refresh", memo_ir, len(same), precision)
            memo = kernel, same, words, launched
            fn = guarded if launched else fn
        static = all(trace.ins[i].step is None for i in active)
        return fn, reads, index("Dest", dest, node.out.buffer), static, memo, strides

    def damp(self, node, vector=False):
        env, spans = self.env, self.env.spans(node.system.port)
        land = np.zeros(spans[None], bool)
        for f, cs in node.system.port.columns:
            if f in env.damped:
                land[spans[f][0] : spans[f][0] + env.size(f.space) * len(cs)] = True
        fn = self.built("damp", damp_ir, env.solver, vector)
        return (
            fn,
            self.table("Land", land, ("damp",), "bool"),
            self.own("Mu", (1,), ("damp",), HOST, life=Lifetime.OUTER),
        )

    def backsub(self, node):
        """The owner's step dl = -(q + E dx)/h and its model decrease, E dx recomputed
        from the members with the linearization's own inputs (the state is not yet
        retracted).
        Several factors on the pivot: one kernel a factor that holds a cross column, in
        the order of their observations. Each adds its members' E dx to the sum carried
        in the step's row, the last takes the step. It reads the pivots and the rows as
        the class's own elimination keeps them: refused by name after another's
        (`check`)."""
        a, opt = self.data[node.pivots], self.choices
        self.at = self.prefix(a["field"])
        if opt.schur.products == "destination":  # (the stored rows' block step)
            return ragged.lanes(self, node, a)
        lin = self.paired(self.linearizations[node.pivots])
        xs = sorted((x for x in a["factors"] if x["cols"]), key=lambda x: x["n"])
        order = fact(
            "backsub.order",
            self.subject(a["field"]),
            tuple(x["k"] for x in xs),
            "order",
        )
        xs, chain = [next(x for x in xs if x["k"] == k) for k in order], []
        # (the step is taken by a factor that has every row, its start cleared where
        # another leaves rows out, `launch.backsub`)
        xs.sort(key=lambda x: x["f"] not in self.partial[node.pivots])
        for j, x in enumerate(xs):
            carry = ("in",) * (j > 0) + ("out",) * (j < len(xs) - 1)
            columns = a["host_col"][x["rowclass"][:, None], x["host_place"]]
            x = dict(x, opts=x["back_opts"])  # (not composed with its products)
            fn = self.observation(
                "owned backsub",
                lin,
                x,
                x["cols"],
                x["mine"],
                fixed_widths=x["fixed"],
                back="jvp"
                if opt.backsub.tangent
                else "jy"
                if opt.backsub.contract
                else True,
                step32=opt.backsub.step32,
                **(dict(carry=carry) if carry else {}),
                **x["opts"],
            )
            self.narrow(lin, x["k"], (fn,))
            chain.append((x, fn, self.table(f"{x['k']}.BCol", columns, BACK)))
        step = dict(life=Lifetime.OUTER)
        x = chain[-1][0]
        tiles, windows = len(self.owners[x["f"]]["tile"]), a["windows"]
        # (its owner fold's split tiles, as many under another budget's windows)
        again = None if windows.again is None else (windows, x["pieces"].count)
        return (
            chain,
            self.own("Model", (tiles,), HOST, BACK, phase=(), again=again, **step),
            self.own("Solved", (1,), BACK, HOST, **step),
        )

    def merit(self, node):
        """A kernel a factor over the owner tables of the class's elimination. Over
        another implementation's elimination none is made: the launch declares the
        elimination's pivots it would read in the class's state (`Launch.private`),
        which the plan site refuses by name (`buffers.crossing`, `check`)."""
        node = self.paired(node)
        opt, out = self.choices, []
        if not G.owned(self, node):
            return G.costs(self, node)
        if node in self.apart:
            return None
        for k, f in enumerate(node.factors):
            owner = self.owners[f]
            self.at = f"merit.{k}."
            fixed = (
                None
                if node.fixed[k] is None
                else tuple(g.buffer.block[0] for g in node.fixed[k])
            )
            stored = node.stored[k] if opt.fold.hoists else ()
            # Read the admitted host facts. The device tables may only be sized.
            host = self.hosts[f]
            kinds, tabs = self.proved(host, node.gathers[k], stored, node.fixed[k])
            major(self, kinds, tabs, node.gathers[k], host, self.memo)
            tabs = {
                name: self.table(name, v, MERIT)
                if isinstance(v, np.ndarray) or segments.form_of(v) is not None
                else v
                for name, v in tabs.items()
            }
            fn = self.observation(
                "owned merit",
                node,
                owner["factor"],
                (),
                None,
                True,
                fixed,
                lower_reads=opt.fold.lower_reads,
                arithmetic=opt.observation_dtype,
                member_fp64=opt.storage.member_fp64,
                stored=stored,
                identity_reads=opt.fold.live_reads,
                precision=opt.operation("merit"),
                owner=Owner((), (), kinds, owner["affine"]),
            )
            self.narrow(node, k, (fn,))
            out.append((fn, kinds, tabs))
        return out


def run_places(lay, slot, via):
    """The places of `slot`'s reader in a declared class's runs (`regular.Places`):
    of the members of a run's first row, alike in each of its rows (a join's runs or
    the batch key's, one member a row). None where the join has no runs."""
    checked = lay.checked_inputs
    if via.maps:
        runs = checked.join_runs(via.start)
        if runs is None:
            return None
        _, length, _, widths = runs
    else:
        length = checked.runs(lay.batch.key)[2]
        widths = np.ones_like(length)
    first = np.cumsum(length * widths) - length * widths
    member = np.arange(int(widths.max(initial=0)))
    live = member < widths[:, None]
    at = np.full(live.shape, -1, np.int64)
    at[live] = lay.place_at(slot, (first[:, None] + member)[live])
    return at


__all__ = ["Setup", "label", "live"]
