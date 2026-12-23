# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The class tier: a declaration compiled once into a class, each scene prepared
against it.

    compile(declaration, hints=None, device="cuda", *, cache=None) -> Class
        `declaration` (`compiler.declaration.declare`: an IR problem, a recipe's
        problem, or a Declaration) under `hints` on `device`: the selection, the
        schedule and the logical plan made from the declaration alone, no scene
        read; then the class's kernels built on the declaration's formal scenes
        (`Class.menu`), each solved once (and with the landmark statistics, where
        the declaration admits them). A new class each call: the class is the
        caller's handle.
    Class.prepare(scene, *, allocate=True, arrays="owned", store_bytes=None)
        a `Prepared` of `scene` (a problem declared as the class): bound to the
        class's nodes, its selection, schedule and plan the class's, its kernels
        looked up in the class's menu.
    default(problem, device="cuda", **asked) -> Class | None
        the process's class of an IR problem's declaration, made on first use: the one
        store of classes, `dsolve.prepare(problem, device)`'s with no other argument
        (any argument is an explicit compile, whose class the caller holds), its
        key the class key, the digest of the labels and the data's admissions, the
        arch, the device and the registered implementations (nothing built from a
        repr).

`dsolve.prepare(problem, device)` with no other argument prepares an IR problem against
the process's class of its declaration and so places its own values (`default`), on a
GPU and where the problem is the class's scene. Every other call, or a class that
refuses the scene, takes the selection's own loop (`runtime.prepared`).

A class's menu (`compiler.generator.compiled.Menu`) is filled by its first scenes: the
formal ones a compile prepares and solves once, else the first scene prepared. It is
sealed then: a later scene looks each kernel up there, registers no owner form and
builds no variant. A kernel the sealed menu lacks is refused by name (`Menu.strict`),
and `dsolve.prepare` takes the selection's loop then, the refusal in its record and route.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import os
import pickle
from dataclasses import fields, is_dataclass, replace
from functools import partial

import torch

from dsolve.compiler.kernel.backend import cuda_arch, get_backend
from dsolve.compiler.kernel.cache import source_sha
from dsolve.compiler.declaration import Declaration, declare
from dsolve.compiler.generator import cards
from dsolve.compiler.generator.compiled import KINDS, Menu
from dsolve.compiler.generator.forms import structural as form
from dsolve.compiler.generator.members import member_scope
from dsolve.compiler.registry import registered
from dsolve.compiler.plan.lower import lower
from dsolve.compiler.plan.prepare import structural
from dsolve.compiler.plan.schedule import Schedule
from dsolve.compiler.plan.select import (
    LADDER_FLOOR,
    ladder,
    proposals,
    speed_windows,
    sparse_reason,
    sparse_request,
    storage_options,
)
from dsolve.compiler.products import made
from dsolve.errors import Refusal, Refused
from dsolve.problem import Problem

from dsolve.runtime.trust_region import kernels
from .compile_key import kernel_cache
from .prepared import Params, Prepared, _device, admitted


class _NoClass(Refused):
    """Keep the per-class reasons available without repeating the remedy."""

    def __str__(self):
        head, *details = self.refusals
        lines = [str(head)]
        for r in details:
            own = "" if r.change == head.change else f"; change: {r.change}"
            lines.append(f"  {r.where}: {r.reason}{own}")
        return "\n".join(lines)


class Class:
    """A compiled class (module docstring). `declaration`, `hints`, `device`, `arch`,
    `cache` (`cc`: its compile cache, on a GPU); `key` the class key; `selection`,
    `schedule` and `plan` (the logical plan) the declaration's, `kept` the ids of the
    nodes they name (`compiler.declaration.bind`); `menu` its kernels.
    For auto storage, `sparse` is the second class if admitted, else `reason`
    records its refusal."""

    def __init__(
        self,
        declaration: Declaration,
        hints,
        device,
        cache,
        first=True,
        *,
        generated_only=False,
    ):
        self.declaration, self.hints, self.cache = declaration, hints, cache
        self.device = _device(device)
        cuda = self.device.type == "cuda"
        if cuda:
            from dsolve.compiler.declaration import admit_storage

            admit_storage(declaration.problem)
        self.arch = cuda_arch(self.device) if cuda else "cpu"
        self.key = declaration.key
        self.sparse = self.reason = None
        self._windowed = self._windows = None
        self._budgets = {}  # (`windowed`: each other budget's class, its own plan)
        fixed, sparse = storage_options(hints)
        self._compile(declaration, fixed, cache, first, generated_only)
        if self.members and declaration.members.eager:
            self.learn(self.members)
            self._formal.clear()
        if sparse is not None:
            whole = declaration
            if (
                self.members
                and declaration.members.eager
                and ladder(hints)
                and speed_windows(self.arch)
            ):
                # Warm the window kernels in place of the whole ones. Keep
                # whole available on demand for covers without a target.
                self._windows = declaration, sparse, generated_only
                with contextlib.suppress(Refused):
                    self.windowed(LADDER_FLOOR)
                    members = replace(declaration.members, eager=False)
                    whole = replace(declaration, members=members)
            try:
                self.sparse = Class(
                    whole, sparse, device, cache, generated_only=generated_only
                )
            except Refused as error:
                self.reason = sparse_reason(error)
            if self.sparse is not None and not declaration.formal:
                self._windows = declaration, sparse, generated_only  # (`windowed`)

    def windowed(self, budget: int):
        """The sparse class under a workspace budget (`Prepared._climb`),
        compiled eagerly for an automatic target or on first use at the ladder's
        floor (`select.LADDER_FLOOR`), whatever the scene's budget, then kept: its
        windows' kernels, which a class compiled without a budget does not build (a
        window changes tables and launch ranges only, so one budget's kernels serve
        every other), and one record of the class store (`_stored`, keyed by its
        hints) for every scene's budget, read again by the next process. Each budget
        its own logical plan, lowered at that budget (`_at_budget`): a plan's key
        carries its storage (`lower`), so two budgets share no identity or receipt.
        Refused where the class
        keeps no declaration to compile it from (one whose formal scene is the
        caller's problem)."""
        if self._windowed is None:
            if self._windows is None:
                why = "the class keeps no declaration to compile its windows from"
                change = "compile with workspace_bytes"
                at = ("not_built", "the class's windows", self.key, why, change)
                raise Refused([Refusal(*at)])
            declaration, hints, generated_only = self._windows
            s = hints.schedule
            storage = replace(s.storage, workspace_bytes=LADDER_FLOOR)
            hints = replace(hints, schedule=replace(s, storage=storage))
            self._windowed = Class(
                declaration,
                hints,
                self.device,
                self.cache,
                generated_only=generated_only,
            )
        w = self._windowed
        if w.schedule.storage.workspace_bytes == budget:
            return w
        if budget not in self._budgets:
            self._budgets[budget] = w._at_budget(budget)
        return self._budgets[budget]

    def _at_budget(self, budget: int):
        """The class at another workspace budget (`windowed`): its kernels and members
        (a window changes no kernel text), its hints, schedule and logical plan at
        `budget`, the plan lowered again from the declaration's problem."""
        sched, hints = _with_workspace(self.schedule, budget), self.hints
        if isinstance(hints.schedule, Schedule):
            hints = replace(hints, schedule=_with_workspace(hints.schedule, budget))
        pb = self.declaration.problem
        plan = made("mixed lowering", lower, pb, sched, pb.solver)
        if plan.refused:
            raise Refused(list(plan.refused))
        other = object.__new__(type(self))
        other.__dict__.update(vars(self))
        other.hints, other.schedule, other.plan = hints, sched, plan
        other.kept = _named(self.selection, sched, plan)
        return other

    def _compile(self, declaration, hints, cache, first, generated_only):
        pb = declaration.problem
        at = dict(
            cls=self.key,
            declared_classes=True,
            declared_first=first,  # (False: the store's, `default`)
            generated_only=generated_only,
        )
        failures = []
        change = "try device='cpu'"
        self.cc, main = None, None
        own = None  # (the selection without a default no scene's cover judged)
        for default, offer in proposals(pb, pb.solver, self.arch, hints, **at):
            if generated_only:
                name = default.use[0][1].partition("@")[0] if default else "plan"
            if isinstance(offer, str):
                failures.append(Refusal("not_built", name, self.key, offer, change))
                continue
            try:  # (the first proposal its build takes: `Prepared`'s rule)
                self._build(declaration, hints, cache, offer, default)
                if failures:
                    skipped = (f"{r.where}: {r.reason}" for r in failures)
                    said = (*skipped, *self.selection.said)
                    self.selection = replace(self.selection, said=said)
                return
            except Refused as refused:  # (the next is tried, the one of none raised)
                if sparse_request(hints) and default is None and main is not None:
                    # Preserve the admitted class's actual refusal (e.g. missing
                    # cuDSS) over a generic uncovered plan with no class.
                    raise main
                main = refused if default is None else main or refused
                if generated_only:
                    failures.extend(
                        replace(r, where=f"{name}: {r.where}") for r in refused.refusals
                    )
                    continue
                if default is None and isinstance(refused, _Uncovered):
                    own = offer
        if generated_only:
            why = "no generated class serves this declaration"
            if main is not None:  # (a build's remedy, e.g. memory, comes first)
                plain, change = change, main.refusals[0].change
                failures = [
                    replace(r, change=change) if r.change == plain else r
                    for r in failures
                ]
            head = Refusal("not_built", "compile", self.key, why, change)
            raise _NoClass([head, *failures])
        if own is None:
            raise main
        # (no proposal's plan covered with no scene read: the selection without a
        # default, its scenes' covers judging it)
        self._build(declaration, hints, cache, own, judged=False)

    def _build(
        self, declaration, hints, cache, offer, default=None, judged=True
    ) -> None:
        """The class of the proposal `offer` (`__init__`): its selection, its plan
        at the placement `default` proposes (else the hint's) covered with no scene
        read (`prepare.structural`; `judged` False: not, its scenes' covers
        judge it), its kernels built on its formal scenes and members; else refused,
        nothing of it kept."""
        cuda, pb = self.device.type == "cuda", declaration.problem
        self.selection = sel = offer()
        if cuda and self.cc is None:
            self.cc = kernel_cache(cache, self.arch)
        asked = Schedule() if hints.schedule is None else hints.schedule
        asked = asked if getattr(default, "plan", None) is None else default.plan
        refused = []
        for sched in asked.orders():  # (the first order whose plan is complete)
            plan = made("mixed lowering", lower, pb, sched, pb.solver)  # (a scene's)
            if not plan.refused:
                break
            refused += plan.refused
        else:
            raise Refused(refused)
        if cuda and judged:  # (a GPU's: the CPU's judged by `_generated_on_the_cpu`)
            try:
                structural(plan, sel, self.arch)
            except Refused as refused:  # (`__init__`: no scene covered it)
                raise _Uncovered(refused.refusals) from None
        self.schedule, self.plan, self.menu = sched, plan, Menu(strict=self.key)
        # (the nodes its products name: a scene's are the class's, its others its own)
        self.kept = _named(sel, sched, plan)
        if cuda:  # (the carrier's)
            if pb.solver.scope == "landmark":
                # The selected lane producer supplies the decision's precision.
                self.menu.trust = {}
            else:
                self.menu.trust = kernels(self.cc)
        n = 1 + bool(declaration.statistics)  # (its query's kernels too)
        card = torch.empty(0, device=self.device).is_cuda  # (a mirror launches none)
        self._solving = hints, n * card  # (each formal scene's, `_solved`)
        makes = None if declaration.formal else declaration.members  # (the caller's)
        pairs = list(makes.make()) if getattr(makes, "make", None) else []
        # (`generator.members`: its sites' values, each learned on its formal scene
        # by `learn` at compile or first use, or read from the class store)
        self.members, self._formal = [m for m, _ in pairs], dict(pairs)
        self._learning = False
        self._store = _stored(self, declaration, hints, pairs) if card else None
        self._restore()
        for scene in declaration.formal:  # (its kernels, each compiled once)
            self._solved(scene)
        self.menu.sealed = bool(declaration.formal or pairs)
        why = getattr(makes, "why", "") or "its declaration states no member (`Formal`)"
        self.unsealed = "" if self.menu.sealed else why  # (why it sealed none)
        self.declaration = replace(declaration, formal=(), members=None)  # (no scene)

    def _solved(self, scene) -> None:  # (its kernels; on a card: their binaries)
        hints, launches = self._solving
        at = hints, self.device, self.cache, True, "owned"
        with Prepared(scene, *at, klass=self) as p:
            for asked in (Params(), Params(statistics=True))[:launches]:
                p.solve(asked)

    def learn(self, members) -> None:
        """The members of `members` not yet learned, each on its formal scene (its
        sites' values and kernels), at compile for eager declarations or before a
        scene they serve is bound. The class store keeps them for the next process.
        A member whose formal scene is refused stays open and is learned again at the
        next scene that takes it: no refusal is kept (one of the device's memory passes
        with it)."""
        todo = [m for m in members if m.open and m in self._formal]
        if self._learning or not todo:
            return
        every, self._learning, self.menu.sealed = self.members, True, False
        try:
            for member in todo:
                self.members = [member]  # (open: its formal scene's values, recorded)
                self._solved(self._formal[member])
                member.open = False
        finally:
            self.members, self._learning, self.menu.sealed = every, False, True
        self._save()

    def _restore(self) -> None:
        """The members and kernels the class store holds for this class, if any: none
        where it has no file or its file is no record of the store's (`_INVALID`, or
        not of `_save`'s layout), each member then learned at its first use. Any other
        failure of the read propagates, a worker deadline's TimeoutError and an I/O
        error too (OSErrors both): it ends the request, it is no missing record."""
        if self._store is None:
            return
        try:
            with open(self._store, "rb") as f:
                kept = pickle.load(f)
        except FileNotFoundError:
            return  # (none yet: learned at first use)
        except _INVALID:
            return  # (a torn or foreign file: learned again, then written anew)
        if not _whole(kept):
            return  # (a record broken inside: learned again, then written anew)
        # (a scoped backend's kernel is keyed by its process's CUDA context: this one's)
        kept = _portable(kept, lambda backend, _: _context(self.device, backend))
        for m in self.members:
            if m.name in kept["members"]:
                m.seen, m.kinds = kept["members"][m.name]
                m.open = False
        self.menu.forms.update(kept["forms"])
        self.menu.kernels.restore(kept["kernels"], self.cc)

    def _save(self) -> None:
        """The learned members and the menu's kernels into the class store: written to
        a file of its own (a name no other writer takes, on a filesystem shared across
        hosts or PID namespaces too), then renamed over the store, so that a reader
        finds the whole of one record or the one before. A known limit: two processes
        that learn different members of one class each write their whole record, the
        last rename wins, and the other's members are learned again at their next
        use."""
        if self._store is None:
            return
        learned = {m.name: (m.seen, m.kinds) for m in self.members if not m.open}
        kept = {"members": learned, "forms": self.menu.forms}
        kept["kernels"] = self.menu.kernels.records()
        kept = _portable(kept, lambda backend, _: _CONTEXT)  # (no process's context)
        os.makedirs(os.path.dirname(self._store), exist_ok=True)
        part = f"{self._store}.{os.getpid()}.{os.urandom(8).hex()}"
        try:
            with open(part, "wb") as f:
                pickle.dump(kept, f, protocol=5)
            os.replace(part, self._store)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.remove(part)
            raise

    def _prepared(self, scene, allocate, arrays, store_bytes, copied=False) -> Prepared:
        at = self.hints, self.device, self.cache, allocate, arrays, store_bytes
        return Prepared(scene, *at, klass=self, _copied=copied)

    @member_scope()
    def prepare(self, scene, *, allocate=True, arrays="owned", store_bytes=None):
        """`scene` prepared against the class (module docstring), its arguments
        admitted as `dsolve.prepare` admits them (`admitted`)."""
        return self._take(scene, allocate, arrays, store_bytes)

    def admits(self, scene):
        """The structural admission of `scene` (its arrays borrowed, nothing
        allocated or read of its values): None, or its refusal."""
        try:
            self._prepared(scene, False, "borrowed", None).close()
        except Refused as refused:
            return refused
        return None

    def _take(self, scene, allocate, arrays, store_bytes, copied=False) -> Prepared:
        """`prepare`'s. `copied`, `dsolve.prepare`'s alone: `scene` its one copy of its
        caller's (arrays "owned"), taken as it is."""
        admitted(scene, self.hints, arrays, store_bytes)
        p = self._prepared(scene, allocate, arrays, store_bytes, copied)
        if p.stages is not None and p.stages.launches is not None:
            p._class.menu.sealed = True  # (its first scene's kernels: the class's)
        return p


class _Uncovered(Refused):
    """A proposal's plan refused by its cover with no scene read (`Class._build`)."""


#: a class store file that is no record of the store's (`Class._restore`): torn or
#: truncated (a write cut short outside `_save`'s rename), or naming a type no longer
#: importable
_INVALID = (pickle.UnpicklingError, EOFError, AttributeError, ImportError, ValueError)


#: what the class store writes for the CUDA context in the identity and the forms of a
#: scoped backend's kernel (`compiled.Kind.scope`): a loaded function belongs to its
#: process's context, so the reading process puts its own there (`Class._restore`)
_CONTEXT = "a process's CUDA context"


def _context(device, backend):
    """The CUDA context `backend` scopes a kernel by in this process
    (`compiled.Kind.scope`): `device`'s, read while it is current (the one its
    kernels load into, whichever device the caller has current)."""
    with torch.cuda.device(device):
        torch.cuda.synchronize()
        return get_backend(backend).context_key()


def _portable(kept: dict, put) -> dict:
    """`kept` (`Class._save`'s record) with the context in each kernel identity and
    form print of a scoped backend (`compiled.Kind.scope`: the backend's name, its
    arch, its context) put as `put(backend, context)`, each identity made once (the
    forms and the kernels share it, as before). A record that holds none, a stock
    class's, is `kept` itself: its store is written byte for byte as before."""
    scoped = {k.backend for k in KINDS.values() if k.backend is not None}
    made = {}

    def at(t):
        if type(t) is not tuple:
            return t
        if t not in made:
            made[t] = t
            for i in range(len(t) - 2):
                if type(t[i]) is str and t[i] in scoped and type(t[i + 1]) is str:
                    made[t] = (*t[: i + 2], put(t[i], t[i + 2]), *t[i + 3 :])
                    break
        return made[t]

    forms = {(d, at(where)): at(i) for (d, where), i in kept["forms"].items()}
    kernels = {at(i): record for i, record in kept["kernels"].items()}
    if all(out is t for t, out in made.items()):
        return kept
    return {"members": kept["members"], "forms": forms, "kernels": kernels}


def _whole(kept) -> bool:
    """`kept` is a record of `_save`'s layout throughout: its three dicts, each
    member's facts a pair, each kernel's record a `Compiled.record` (seven fields)
    and each form's kernel among the records. Any other is no store
    (`Class._restore`)."""
    if type(kept) is not dict or set(kept) != {"members", "forms", "kernels"}:
        return False
    members, found, kernels = kept["members"], kept["forms"], kept["kernels"]
    if any(type(x) is not dict for x in (members, found, kernels)):
        return False
    pairs = all(type(v) is tuple and len(v) == 2 for v in members.values())
    records = all(type(r) is tuple and len(r) == 7 for r in kernels.values())
    try:
        return pairs and records and all(i in kernels for i in found.values())
    except TypeError:  # (an identity no dict holds)
        return False


def _stored(klass, declaration, hints, pairs) -> str | None:
    """The class store's file of `klass` in its compile cache, keyed as its kernels are
    (the engine's source, the members' recipe's, the class key, its labels, its hints
    and the implementations it may select) and by torch's and Triton's whole versions
    (`cards.versions`) and the stack the launch choices are read for (`cards.stack`),
    None where its hints have no form. The recipe's source is that of every function
    its member factory reaches: a `partial`'s function and arguments, and the
    function a wrapper names in its `__wrapped__` (`dsolve.compile`'s closures name
    the recipe's factory there)."""
    if not pairs:
        return None
    own, todo = hashlib.sha256(), [declaration.members.make]
    while todo:  # (the member factory's functions: their modules' source)
        x = todo.pop()
        if isinstance(x, partial):
            todo += [x.func, *x.args]
        else:
            if (inner := inspect.unwrap(x, stop=lambda f: f is not x)) is not x:
                todo.append(inner)  # (the function it wraps: one step)
            try:
                path = inspect.getsourcefile(x)
            except TypeError:  # (a builtin or a value: no source of its own)
                path = None
            if path:
                with open(path, "rb") as f:
                    own.update(f.read())
    own = own.hexdigest()
    every = tuple((i.name, i.version) for i in registered(requested=True))
    names = tuple((m.name, sorted(m.general), sorted(m.rows.items())) for m, _ in pairs)
    stack = (cards.versions(), cards.stack())
    at = (source_sha("."), own, stack, klass.key, declaration.unhashed, klass.arch)
    at += (every, names, declaration.statistics, declaration.residuals)
    digest = form((at, hints, sorted(klass.cc.disabled)))
    if digest is None:
        return None
    return os.path.join(klass.cc.directory, "classes", digest + ".pkl")


def _with_workspace(schedule, budget):
    """`schedule` with its storage's workspace budget `budget` (`Class._at_budget`)."""
    return replace(schedule, storage=replace(schedule.storage, workspace_bytes=budget))


def _named(*products) -> frozenset:
    """The ids of the nodes `products` name: in a field, a container or a node's."""
    seen, out, todo = set(), set(), list(products)
    while todo:
        x = todo.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        if hasattr(type(x), "__identity__"):
            out.add(id(x))
        if is_dataclass(x) and not isinstance(x, type):
            todo.extend(getattr(x, f.name) for f in fields(x))
        elif type(x) in (tuple, list, set, frozenset):
            todo.extend(x)
        elif type(x) is dict:
            todo.extend((*x.keys(), *x.values()))
    return frozenset(out)


@member_scope()
def compile(
    declaration, hints=None, device="cuda", *, cache=None, generated_only=False
) -> Class:
    """The class of `declaration` (module docstring), its arguments admitted as
    `dsolve.prepare` admits them (`admitted`)."""
    mine = isinstance(declaration, Declaration)
    hints = admitted(declaration.problem if mine else declaration, hints, "owned")
    return Class(
        declare(declaration), hints, device, cache, generated_only=generated_only
    )


#: the process's classes by (class key, the labels' and admissions' digest, arch,
#: device, the registered implementations): `default`'s (None: the problem is no
#: class's scene there)
_DEFAULTS: dict = {}

#: the arguments of `dsolve.prepare` the store serves: none but the problem and device
BARE = dict(hints=None, cache=None, allocate=True, arrays="owned", store_bytes=None)


def default(problem, device="cuda", **asked) -> Class | None:
    """The process's class of `problem`'s declaration (module docstring), for the
    call that gave the problem and the device alone (`asked` the rest of
    `dsolve.prepare`'s arguments, as `BARE`): any other argument is an explicit
    compile (`compile`), its class the caller's, and gets None here, as a problem
    that is no class's scene does."""
    if asked != BARE or isinstance(problem, Problem):
        return None  # (a recipe's: the loop proposes its declared classes)
    if (dev := _device(device)).type != "cuda":
        return None
    try:
        declaration, arch = declare(problem), cuda_arch(dev)
    except Refused:  # (a node the class cannot make again: no class's scene)
        return None
    every = tuple(map(id, registered(requested=True)))  # (the registry's now)
    k = declaration.key, declaration.unhashed, arch, str(dev), every
    if k not in _DEFAULTS:
        hints = admitted(problem, None, "owned")  # (`dsolve.prepare`'s own admission)
        try:
            _DEFAULTS[k] = Class(declaration, hints, dev, None, False)
        except Refused:  # (no class: the loop's)
            _DEFAULTS[k] = None
    return _DEFAULTS[k]


__all__ = ["Class", "compile", "default"]
