# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""CUDA graphs of an outer (`driver.drive`): per phase of a solve the
first outer runs eagerly (it compiles and loads every kernel, takes the phase's Jacobi
scale, makes the libraries' workspaces on the capture stream), the next one is captured
into a graph with its own memory pool, and the phase's remaining outers replay it. The
graph is kept for the next solve: there, after the phase's eager
outer, it is replayed again when every slot it read from outside the capture (a slot the
capture did not re-bind) is still bound to the same tensor -- the stages' buffers
written in place, a solve's data copied into them -- else recorded anew in its place.
The stages say whether they can be captured (`Stages.capturable`: no host read and no
host-dependent branch inside an outer, every buffer read across outers written in
place).

    Capture(device)        an Engine's: its stream (a closed Capture's on the
                           device, else a new one), the kept graphs (`kept`, {phase
                           key: _Kept}), the counts (graphs, replays, reused);
                           `close()` at the Engine's
      on()                 a solve's context: the solve runs on the capture stream,
                           ordered after the caller's stream (and the caller's after it
                           on exit); a capture needs a stream other than the default one
      regions(fns, roots, key, reads)  the phase's graphs, a region each
                           (`driver.Boundary`), and `body(fn, key, name)` its
                           host steps': kept while their slots are bound as they read
                           them, else `record`'s
      record(fn)           fn() captured into a new graph (no garbage collection
                           inside it)
      replay(graph)

The inventory (`inventory`). A strict
walk from the owner roots (the driver's: the stages and the trust-region carrier): a
non-empty CUDA tensor is a slot, named by its steps; a scalar, a set of scalars, a
reviewed leaf (`LEAVES`) or an installed codegen backend's kernel
(`compiler.kernel.backend.kernel_types`) ends a branch; a dict's values, a list's and a
tuple's items, the declared fields (`__dict__` and `__slots__`) of a dsolve object, a
dataclass or a SimpleNamespace, a bound method's object and function, a function's
closure cells and defaults and a partial's function and arguments are walked; a class's
`__capture_children__()` (a {name: child} dict) replaces its objects' fields. Anything
else -- another library's object, a class, a set of objects, a branch deeper than
`MAX_DEPTH` -- raises IncompleteInventory naming its path (register a reviewed leaf, or
declare the class's children). A container met again (shared, or a cycle) is walked
once: its other paths are recorded as aliases of the first. A declaration
(`__capture_children__`) returns its object's children and installs or removes no
backend: a walk classifies with the backends installed when it started.

The guards. A kept graph is replayed again only when every slot it read
from outside its capture is the same tensor at the same pointer, shape, strides and
dtype, and every alias still names the same container (`regions`; else recorded anew;
their paths looked up together, each node once from its parent: `_resolved`, the check
ending at the first change); a capture re-binding a slot a host step reads is an error
(`regions`); no garbage
collection inside a capture (`frozen_gc`); a capture that raises is ended (`captured`).

What the guards assume and do not prove (the capturable stages' contract,
`driver.Stages`): the stages' structure and the Python values their outers branch on are
fixed per plan and phase; a buffer read across outers keeps its storage and
is written in place, fresh before its readers; a phase's later captures take its first
capture's Python path.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import functools
import gc
import types
import weakref

import numpy as np
import torch

from dsolve.compiler.kernel.backend import kernel_types
from ..expr.core import Expr
from ..ir.functions import cell_value, closure_cells


class CaptureAuditError(RuntimeError):
    pass


class IncompleteInventory(CaptureAuditError):
    """The inventory's walk met what it cannot see into (module docstring): `path` its
    name, `kind` its type's."""

    def __init__(self, steps: tuple, v, why: str):
        t = type(v)
        self.path, self.kind = _name(steps), f"{t.__module__}.{t.__qualname__}"
        super().__init__(
            f"{self.path}: {self.kind}, {why} -- the capture's inventory cannot see "
            "into it: register a reviewed leaf (`capture.LEAVES`) or give its class "
            "`__capture_children__`"
        )


# capture_begin / capture_end / replay update the default CUDA generator's graph state
# in place; under inference mode both normal and inference tensors may be updated in
# place (a first capture made under inference mode -- a caller's -- would otherwise
# break every later one made outside it). The captured work runs in the caller's mode.
@contextlib.contextmanager
def captured(graph):
    """Capture the block into `graph`. When the block raises, the capture is ended and
    the block's error propagates (the invalidated capture's own end error is attached as
    a note, never in its place)."""
    with torch.inference_mode():
        graph.capture_begin(capture_error_mode="thread_local")
    try:
        yield
    except BaseException as e:
        try:
            with torch.inference_mode():
                graph.capture_end()
        except RuntimeError as end:
            e.add_note(
                f"(ending the invalidated capture then raised: {type(end).__name__}: "
                f"{str(end).splitlines()[0] if str(end) else ''})"
            )
        raise
    with torch.inference_mode():
        graph.capture_end()


@contextlib.contextmanager
def frozen_gc():
    """No garbage collection inside a capture (a collection there can finalize a Triton
    kernel and unload its module): the collector off; a collection started anyway (an
    explicit gc.collect()) finds the heap frozen, finalizes nothing, and fails the
    capture at the block's end."""
    started = []

    def guard(phase, info):
        if phase == "start":
            gc.freeze()
            started.append(info["generation"])

    was = gc.isenabled()
    gc.disable()
    gc.callbacks.append(guard)
    try:
        yield
    finally:
        gc.callbacks.remove(guard)
        if started:
            gc.unfreeze()
        if was:
            gc.enable()
    if started:
        raise CaptureAuditError(
            f"{len(started)} garbage collection(s) started inside a CUDA-graph "
            "capture: move the gc.collect() out of the outer"
        )


#: never a slot, never walked into (their exact types)
_SCALARS = frozenset(
    {int, float, complex, bool, str, bytes, type(None), type(...), slice, range}
)

#: the reviewed leaves: never a slot, never walked into (their subclasses too)
LEAVES = (
    np.ndarray,  # host memory (an object array is refused)
    np.generic,  # a numpy scalar
    enum.Enum,  # a member: a constant
    type(torch.device("cpu")),  # the real class, also under ZeroGPU's stand-in
    torch.dtype,
    torch.layout,
    torch.memory_format,
    torch.Size,  # its ints
    torch.cuda.Event,  # a CUDA event: no memory of the graph's
    torch.cuda.Stream,
    torch.Generator,  # an RNG's state
    types.ModuleType,  # a module: its globals are code, every plan's
    weakref.ReferenceType,  # a back-reference, never ownership
    Expr,  # a node of a symbolic expression graph (`dsolve.expr`): no tensor
)

#: the attributes walked of a bound method, a builtin, a function and a partial
_ATTRS = {
    "method": ("__self__", "__func__"),
    "builtin": ("__self__",),
    "function": ("__defaults__", "__kwdefaults__"),
    "partial": ("func", "args", "keywords"),
}

#: a branch deeper than this many steps is refused (IncompleteInventory)
MAX_DEPTH = 64


def _dmap(c: type) -> bool:
    m = getattr(c, "__module__", None) or ""
    return m == "dsolve" or m.startswith("dsolve.")


@functools.cache
def _classify(t: type, kernels: tuple) -> str:
    """How the walk meets an object of type `t`, `kernels` the installed backends'
    kernel types (`kernel_types()`, read once at each entry into this module: a walk
    sees the backends installed when it starts, never an earlier entry's), so a
    declaration (`__capture_children__`) returns its object's children and installs or
    removes no backend."""
    if t in _SCALARS:
        return "leaf"
    if issubclass(t, torch.Tensor):
        return "tensor"
    if issubclass(t, (set, frozenset)):
        return "set"
    if issubclass(t, (np.ndarray, np.generic)):
        return "array"
    if issubclass(t, LEAVES) or issubclass(t, kernels):
        return "leaf"  # (a backend's kernel: its code and compiled binaries)
    if issubclass(t, dict):
        return "dict"
    if issubclass(t, (list, tuple)):
        return "seq"
    if issubclass(t, type):
        return "class"
    if hasattr(t, "__capture_children__"):
        return "declared"
    for how, kind in (
        ("method", types.MethodType),
        ("builtin", types.BuiltinMethodType),
        ("function", types.FunctionType),
        ("partial", functools.partial),
    ):
        if issubclass(t, kind):
            return how
    if (
        issubclass(t, types.SimpleNamespace)
        or dataclasses.is_dataclass(t)
        or any(_dmap(c) for c in t.__mro__[:-1])
    ):
        return "owner"
    return "unseen"


@functools.cache
def _declared(t: type) -> tuple:
    """The `__slots__` fields of `t`'s classes, its bases' first (`__dict__` and
    `__weakref__` not)."""
    out = []
    for c in reversed(t.__mro__):
        names = c.__dict__.get("__slots__", ())
        for n in (names,) if isinstance(names, str) else names:
            if n.startswith("__") and not n.endswith("__"):
                n = f"_{c.__name__.lstrip('_')}{n}"  # a private name, mangled
            if n not in ("__dict__", "__weakref__") and n not in out:
                out.append(n)
    return tuple(out)


def _children(v, how: str) -> list:
    """The walk's children of `v` (met as `how`), [((kind, key), child)], scalars left
    out: kind 0 a dict's keys, 1 a list's or tuple's indices, 2 attributes (an owner's
    fields, `_ATTRS`), 3 a function's closure cells, 4 `__capture_children__`'s
    names."""
    if how == "dict":
        items = [((0, k), x) for k, x in v.items()]
    elif how == "seq":
        items = [((1, i), x) for i, x in enumerate(v)]
    elif how == "owner":
        d = getattr(v, "__dict__", None)
        items = [((2, k), x) for k, x in (d.items() if isinstance(d, dict) else ())]
        for n in _declared(type(v)):
            if (x := getattr(v, n, _GONE)) is not _GONE:  # else an unset slot
                items.append(((2, n), x))
    elif how == "declared":
        kids = v.__capture_children__()
        if not isinstance(kids, dict):
            raise TypeError(
                f"{type(v).__qualname__}.__capture_children__() returned a "
                f"{type(kids).__name__}, not a dict of its children"
            )
        items = [((4, k), x) for k, x in kids.items()]
    else:
        items = [((2, n), getattr(v, n)) for n in _ATTRS[how]]
        if how == "function":
            items += [((3, i), x) for i, x in closure_cells(v)]
    return [(k, x) for k, x in items if type(x) not in _SCALARS]


#: no child there (a dropped key, a short list, an unset slot, a changed container)
_GONE = object()


def _child(v, kind: int, k, how: str, kids: dict | None = None):
    """`v`'s child at (kind, key) now (`_children`'s rules, by key), else _GONE; `how`
    (`_classify`) and `kids` (its `__capture_children__()`) the caller's for `v`."""
    if kind == 0:
        return v.get(k, _GONE) if how == "dict" else _GONE
    if kind == 1:
        return v[k] if how == "seq" and k < len(v) else _GONE
    if kind == 3:
        cells = v.__closure__ if how == "function" else None
        return cell_value(cells[k], _GONE) if cells and k < len(cells) else _GONE
    if kind == 4:
        if how != "declared":
            return _GONE
        return (v.__capture_children__() if kids is None else kids).get(k, _GONE)
    if how == "owner":
        d = getattr(v, "__dict__", None)
        if isinstance(d, dict) and k in d:
            return d[k]
        return getattr(v, k, _GONE) if k in _declared(type(v)) else _GONE
    return getattr(v, k, _GONE) if k in _ATTRS.get(how, ()) else _GONE


def inventory(roots: dict, depth: int = MAX_DEPTH) -> tuple:
    """(slots, aliases) of `roots` (name -> object; module docstring): slots {steps:
    CUDA tensor}, steps (root name, (kind, key), ...) (`_children`), depth first in
    their order; aliases {steps: the steps the walk met that container at first}. An
    explicit stack, not a recursive closure (a closure that calls itself is a reference
    cycle, and it would hold the inventory's tensors until a garbage collection); the
    containers held while it walks (an object a declaration made for it keeps its
    id)."""
    out, aliases, first, held, kernels = {}, {}, {}, [], kernel_types()
    todo = [((name,), root) for name, root in reversed(roots.items())]
    while todo:
        steps, v = todo.pop()
        how = _classify(type(v), kernels)
        if how == "tensor":
            if v.is_cuda and v.numel():
                out[steps] = v
            continue
        if how == "leaf":
            continue
        if how == "array":
            if v.dtype.hasobject:
                raise IncompleteInventory(steps, v, "an object array")
            continue
        if how == "set":
            if all(type(x) in _SCALARS for x in v):
                continue
            raise IncompleteInventory(steps, v, "a set of objects (no path to each)")
        if how == "unseen":
            raise IncompleteInventory(steps, v, "not a dsolve object")
        if how == "class":
            raise IncompleteInventory(
                steps,
                v,
                f"the class {v.__qualname__} (its attributes are every plan's)",
            )
        if id(v) in first:
            aliases[steps] = first[id(v)]
            continue
        if len(steps) > depth:
            raise IncompleteInventory(steps, v, f"deeper than {depth} steps")
        first[id(v)] = steps
        held.append(v)
        todo.extend((steps + (k,), x) for k, x in reversed(_children(v, how)))
    return out, aliases


def _node(roots: dict, steps: tuple, kernels: tuple):
    """The object at `steps` now, looked up where the walk found it (no walk), else
    _GONE; `kernels` its entry's read of the kernel types (`_classify`)."""
    v = roots.get(steps[0], _GONE)
    for kind, k in steps[1:]:
        if v is _GONE:
            break
        v = _child(v, kind, k, _classify(type(v), kernels))
    return v


def _live(v):
    return v if isinstance(v, torch.Tensor) and v.is_cuda and v.numel() else None


def _moved(pre: dict, now: dict) -> set:
    """The slots of `pre` ({steps: (weakref, fingerprint)}) bound `now` ({steps: the
    object there}) to another tensor or to other memory; a gone one is not moved."""
    return {
        s
        for s, (r, fp) in pre.items()
        if (t := _live(now[s])) is not None and (t is not r() or _fingerprint(t) != fp)
    }


def _plan(paths) -> tuple:
    """`paths` as a tree for `_resolved`: (the root names, [(a node's steps, ((step,
    its child's steps), ...))], a node before its children)."""
    tree: dict = {}
    for p in paths:
        node = tree
        for step in p:
            node = node.setdefault(step, {})
    order, todo = [], [((name,), sub) for name, sub in tree.items()]
    while todo:
        steps, sub = todo.pop()
        if sub:
            kids = tuple((step, steps + (step,)) for step in sub)
            order.append((steps, kids))
            todo.extend((c, sub[step]) for step, c in kids)
    return tuple(tree), order


def _resolved(roots: dict, plan: tuple) -> dict:
    """{steps: `_node(roots, steps)`} of every node of `plan` (`_plan`): each looked up
    once from its parent, a shared prefix walked once, a declared object's children
    asked once."""
    names, order = plan
    kernels, now = kernel_types(), {(n,): roots.get(n, _GONE) for n in names}
    for steps, kids in order:
        if (v := now[steps]) is _GONE:
            now.update((c, _GONE) for _, c in kids)
            continue
        how = _classify(type(v), kernels)
        ask = v.__capture_children__() if how == "declared" else None
        for (kind, k), c in kids:
            now[c] = _child(v, kind, k, how, ask)
    return now


def _name(steps: tuple) -> str:
    return steps[0] + "".join(
        f"[{k!r}]"
        if kind == 0
        else f"[{k}]"
        if kind == 1
        else f".__closure__[{k}]"
        if kind == 3
        else f".{k}"
        for kind, k in steps[1:]
    )


def _fingerprint(t: torch.Tensor) -> tuple:
    return t.data_ptr(), tuple(t.shape), t.stride(), t.dtype


class _Kept:
    """A phase's kept graphs (`Capture.regions`), its host steps' bodies
    (`Capture.body`), the slots they read from outside their captures ({steps:
    (weakref, fingerprint)}) and the aliases that held through them ({steps: the first
    steps}); `plan` the tree of their paths only (`_plan`: a path holds its keys)."""

    __slots__ = ("graphs", "slots", "aliases", "bodies", "plan")

    def __init__(self, graphs: list, slots: dict, aliases: dict):
        self.graphs, self.slots, self.aliases, self.bodies = graphs, slots, aliases, {}
        self.plan = _plan([*slots, *aliases, *aliases.values()])

    def changed(self, roots: dict):
        """The names of the slots no longer bound as the graphs read them -- the same
        tensor at the same memory (its fingerprint) -- and of the
        aliases that no longer name one container, in order (a generator: the first one
        is enough to record anew): every path looked up at once (`_resolved`)."""
        now = _resolved(roots, self.plan)
        for s, (r, fp) in self.slots.items():
            t = _live(now[s])
            if t is None or t is not r() or _fingerprint(t) != fp:
                yield _name(s)
        for a, c in self.aliases.items():
            if (n := now[a]) is _GONE or n is not now[c]:
                yield f"{_name(a)} (an alias of {_name(c)})"


#: per device, the streams of closed Captures, each taken again by the next Capture
#: there (`close`): the caching allocator reuses a block freed on a stream for that
#: stream's allocations only, so a new stream per plan would keep every closed
#: plan's freed blocks cached and unused (reserved growing per plan); a live
#: Capture's is its own.
_IDLE: dict = {}


class Capture:
    """An Engine's CUDA graphs (module docstring)."""

    def __init__(self, device):
        self.device = torch.device(device)
        idle = _IDLE.get(self.device)
        self.stream = idle.pop() if idle else torch.cuda.Stream(self.device)
        self.kept: dict = {}  # {phase key: _Kept}
        self.graphs = self.replays = self.reused = 0

    @contextlib.contextmanager
    def on(self):
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        try:
            with torch.cuda.stream(self.stream):
                yield self
        finally:
            caller.wait_stream(self.stream)

    def regions(self, fns: list, roots: dict, key, reads: tuple = ()) -> list:
        """Phase `key`'s graphs, one a region `fns`, kept and recorded together (a
        region may read an earlier one's memory): the kept ones when every slot they
        read from outside their captures and every alias is bound as they read it, else
        each recorded; a capture re-binding a stages' attribute in `reads` is an error
        (`driver.Boundary`). One walk a record."""
        # stale graphs freed before their successors record
        kept = self.kept.pop(key, None)
        if kept is not None and next(kept.changed(roots), None) is None:
            self.kept[key] = kept
            self.reused += len(kept.graphs)
            return kept.graphs
        kept = None  # (their pools released before the record, not held through it)
        found, aliases = inventory(roots)
        pre = {s: (weakref.ref(t), _fingerprint(t)) for s, t in found.items()}
        del found
        graphs = [self.record(fn) for fn in fns]
        now = _resolved(roots, _plan(pre))
        # the kernel types read after the record (a backend its fn() made is seen)
        walk = functools.partial(_node, roots, kernels=kernel_types())
        moved = _moved(pre, now)
        bad = sorted(
            {
                s[1][1]
                for s in moved
                if s[0] == "stages"
                and s[1][1] in reads
                and now[s].data_ptr() != pre[s][1][0]
            }
        )
        if bad:
            raise CaptureAuditError(
                f"phase {key}: a host step's slot(s) {bad} re-bound during the capture "
                "(place them before the phase, write them in place)"
            )
        # every slot but those a capture re-bound, unreached slots still checked; an
        # alias kept when its two paths, each walked by itself (`_node`), still reach
        # one container (a container a declaration builds at each ask is none)
        self.kept[key] = _Kept(
            graphs,
            {s: v for s, v in pre.items() if s not in moved},
            {
                a: c
                for a, c in aliases.items()
                if (n := walk(a)) is not _GONE and n is walk(c)
            },
        )
        return graphs

    def body(self, fn, key, name: str) -> torch.cuda.CUDAGraph:
        """Phase `key`'s host-step body `name`: kept with its `regions` (dropped with
        them), else fn() recorded."""
        unit = self.kept[key].bodies
        if name in unit:
            self.reused += 1
        else:
            unit[name] = self.record(fn)
        return unit[name]

    def record(self, fn) -> torch.cuda.CUDAGraph:
        """fn() captured into a new graph (recorded, not run)."""
        # the eager outer's work done before the pool switches (once a phase)
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with frozen_gc(), captured(graph):
            fn()
        self.graphs += 1
        return graph

    def replay(self, graph) -> None:
        with torch.inference_mode():
            graph.replay()
        self.replays += 1

    def close(self) -> None:
        """The Engine's close: the graphs dropped, the stream left to the next Capture
        on the device (`_IDLE`)."""
        if self.stream is not None:
            self.kept = {}
            _IDLE.setdefault(self.device, []).append(self.stream)
            self.stream = None


__all__ = [
    "Capture",
    "CaptureAuditError",
    "IncompleteInventory",
    "LEAVES",
    "MAX_DEPTH",
    "captured",
    "frozen_gc",
    "inventory",
]
