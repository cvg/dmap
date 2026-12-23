# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A class's declaration: what a problem declares before any scene, the input of
`dsolve.compile`, and the binding of a scene to it.

    declare(problem, formal=(), statistics=False, residuals=False) -> Declaration
        `problem` an IR problem (its nodes, no input datum read) or a recipe's
        problem (`to_ir`'s "declaration": no value or extent read), or a Declaration
        (itself). `formal`: the scenes a compile builds the class's kernels on
        (`runtime.compiled_class`, which keeps none of them), each a problem declared as this
        one; `statistics`: the class admits the solve's landmark statistics (its
        query's kernels are built with the class's)
    bind(declaration, scene, kept=None) -> (ir.Problem, names)
        `scene` (a problem with the class's key) on the class: each node the class's
        products name (`kept`, their ids; None: every node) the class's own, every
        other node the scene's, each node it refers to bound so; the scene's input
        data on the bound nodes, its trust region and its label. `names` {bound node:
        the scene's node}: how a scene's labels and its own nodes are read. Refused
        when the scene's class key is not the class's, or its labels and declared facts
        (`Declaration.unhashed`)

A declaration is made from the class key's walk (`plan.select.class_key`: the
encoder's, `compiler.kernel.cache.numbered`), one walk: its nodes are the nodes that walk
numbers, by number, each copied with every field the key does not hash at its
default but its label and its declared facts (cleared: a phase's iterations, a
table's injectivity read from its rows, `metadata {"key": False}`. Kept and in the
digest: a recipe's declared injectivity, `ir.nodes.DIGESTED`), its trust region
with the settings given with the data at their defaults (`plan.lower.settings`). So
a scene's value has no field of the class to sit in: it is read from the scene being
bound (`bind`: the scene's own nodes where the class's products name none, its trust
region, its labels through `names`), and a scene declared as the class numbers its
nodes the same whatever its sizes and values.
What the class keeps that the key does not hash is in the values its nodes hold: a
function and the names it binds its inputs by (`At.name`: the class's function's own).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import MISSING, dataclass, fields, is_dataclass, replace
from functools import partial

from ..errors import Refusal, Refused
from ..factors.loss import Runtime
from ..ir.builder import Problem as IRProblem
from ..ir.nodes import computed, Data, Factor, native
from ..problem import Problem
from ..problem.incidence import ComputedRows
from dsolve.compiler.kernel.cache import key as cache_key
from dsolve.compiler.kernel.cache import numbered
from dsolve.compiler.problem_to_ir import to_ir
from .plan.lower import settings


@dataclass(frozen=True, eq=False)
class Declaration:
    """`problem`: the class's nodes, gauges, damped fields and trust region, no input
    data, no value the key does not hash (module docstring); `recipe`: declared by a
    recipe's problem (its scenes are, and are bound by its names); `key`: the
    class key (`plan.select.class_key`); `nodes`: its nodes by number; `formal`: the
    scenes a compile builds the class's kernels on; `statistics`: the landmark
    statistics admitted, `unhashed` the digest of its labels and declared facts, which
    a scene bound to it has too (`bind`); `members`:
    the recipe's members, each with its formal scene (`generator.members.Formal`: a
    recipe states them as its problem's `_members`),
    built where the declaration names no formal scene of its own; `residuals`: the
    row query admitted, its kernels (every field, fp64) built before the menu seals
    (`Prepared.residuals`)."""

    problem: IRProblem
    recipe: bool
    key: str
    nodes: tuple
    formal: tuple = ()
    statistics: bool = False
    unhashed: str = ""
    members: object = None
    residuals: bool = False


def _unkeyed(f) -> bool:
    return "key" in f.metadata and f.metadata["key"] is False


def _inline(problem, read):
    """Point kernels inline the logical fp64 expression at its physical leaves."""
    inputs = [a.field for a in read.inputs]
    return (
        problem.solver.scope == "landmark"
        and read.schema.dtype == "float64"
        and any(native(f) for f in inputs)
        and all(
            isinstance(f, Data) and (native(f) or f.schema.dtype == "float64")
            for f in inputs
        )
    )


def admit_storage(problem) -> None:
    """Keep computed data on readers that bind the physical leaves.
    Read declarations only, before building kernel text. The torch evaluators do not
    require it.
    """
    if not isinstance(problem, IRProblem):
        reads = (
            (f.name, name, (v.leaf,))
            for f in problem.factors.values()
            for name, v in f.data.items()
            if isinstance(v, ComputedRows)
        )
    else:
        reads = (
            (f.label, a.name, a.field.leaf_names())
            for f in problem.of(Factor)
            for a in f.inputs
            if computed(a.field) and not _inline(problem, a.field)
        )
    refused = [
        Refusal(
            "not_built",
            f"factor {factor!r} data {name!r}",
            f"physical computed leaf {leaves!r}",
            "generated storage cannot bind a physical computed leaf",
            "supply the result rows as data, or solve on the CPU",
        )
        for factor, name, leaves in reads
    ]
    if refused:
        raise Refused(refused)


def _kept(f) -> bool:
    """A field the key does not hash that a class keeps: a label, a declared fact."""
    return f.name == "label" or "digest" in f.metadata


def _scenes(make, key, unhashed) -> list:
    """A recipe's formal scenes, made when a compile asks for them: none where its
    problem was edited since, so that they describe a different class."""
    scenes = list(make())
    sample = to_ir(scenes[0][1], data="declaration")[0]
    original, nodes = numbered("class", sample, settings(sample.solver))
    return scenes if original == key and _unhashed(nodes) == unhashed else []


def declare(problem, formal=(), statistics=False, residuals=False) -> Declaration:
    """`problem`'s declaration (module docstring)."""
    if isinstance(problem, Declaration):
        return problem
    recipe = isinstance(problem, Problem)
    if not (recipe or isinstance(problem, IRProblem)):
        what = type(problem).__name__
        why = "a declaration is an IR problem's or a recipe's"
        raise Refused(
            [Refusal("setting", "declare", what, why, "pass a problem or a recipe")]
        )
    pb = to_ir(problem, data="declaration")[0] if recipe else problem
    key, walked = numbered("class", pb, settings(pb.solver))
    memo = {}  # (each node's copy: the class's own, cleared)

    def ours(x):
        if id(x) not in memo:
            memo[id(x)] = _moved(x, ours)
            for f in fields(x):
                if _unkeyed(f) and not _kept(f):
                    cleared = None if f.default is MISSING else f.default
                    object.__setattr__(memo[id(x)], f.name, cleared)
        return memo[id(x)]

    out = IRProblem()
    out.nodes, out.gauges = list(map(ours, pb.nodes)), list(map(ours, pb.gauges))
    out.damped = tuple(map(ours, pb.damped))
    ours = tuple(map(ours, walked))
    given = [f for f in fields(pb.solver) if f.metadata["bind"] == "data"]
    out.solver = replace(pb.solver, **{f.name: f.default for f in given})
    at = out, recipe, key, ours, tuple(formal), bool(statistics)
    unhashed = _unhashed(walked)
    members = getattr(problem, "_members", None) if recipe else None
    if getattr(members, "make", None):  # (its scenes: the problem's settings)
        make = partial(_scenes, partial(members.make, problem), key, unhashed)
        members = replace(members, make=make)
    return Declaration(
        *at,
        unhashed=unhashed,
        members=members,
        residuals=bool(residuals),
    )


def bind(declaration: Declaration, scene, kept=None) -> tuple:
    """`scene` on the class (module docstring)."""
    key, walked = numbered("class", scene, settings(scene.solver))
    if key != declaration.key or _unhashed(walked) != declaration.unhashed:
        what = "its declaration" if key != declaration.key else "its labels"
        why = "a class binds the scenes declared as it (its class key, its labels and "
        why += "its declared facts)"
        if (differs := _difference(declaration, scene, walked)) is not None:
            setting, was, now = differs
            why = f"{setting}: compiled with {was}, this problem has {now} ({why})"
        change = "compile the changed problem"
        raise Refused([Refusal("setting", "prepare", what, why, change)])
    ours, out = dict(zip(map(id, walked), declaration.nodes, strict=True)), {}

    def bound(x):
        if id(x) not in out:
            mine = ours[id(x)]
            shared = kept is None or id(mine) in kept
            out[id(x)] = mine if shared else _moved(x, bound)
        return out[id(x)]

    pb = IRProblem(scene.label)
    pb.nodes, pb.gauges = list(map(bound, scene.nodes)), list(map(bound, scene.gauges))
    pb.damped, pb.solver = tuple(map(bound, scene.damped)), scene.solver
    pb.input_data = {(bound(n), s): v for (n, s), v in scene.input_data.items()}
    return pb, {bound(n): n for n in walked}


def _difference(declaration, scene, walked):
    """(what, compiled, given) of the first keyed setting in which `scene` differs
    from `declaration`: a solver field the key binds, else a node's own field in the
    walk's order (its references compared by the walk itself); None: none found."""
    was, now = declaration.problem.solver, scene.solver
    for f in fields(now):
        if f.metadata["bind"] != "data" and getattr(was, f.name) != getattr(
            now, f.name
        ):
            return f"solver {f.name}", *(repr(getattr(x, f.name)) for x in (was, now))
    if len(walked) != len(declaration.nodes):  # (the terms only one side has)
        sides = [Counter(map(_label, s)) for s in (declaration.nodes, walked)]
        only = [", ".join(sorted(a - b)) or "none" for a, b in (sides, sides[::-1])]
        return "its terms", *only
    refs = {id(n) for s in (declaration.nodes, walked) for n in s}
    for mine, given in zip(declaration.nodes, walked):
        if type(mine) is not type(given):
            return "a term", _label(mine), _label(given)
        if (found := _diff(mine, given, refs, _label(given), top=True)) is not None:
            return found[0], repr(found[1]), repr(found[2])
    return None


def _label(node) -> str:
    """A node by its kind and its public label (its own, else its field's)."""
    kind = re.sub(r"(?<!^)(?=[A-Z])", "_", type(node).__name__).lower()
    of = getattr(node, "field", None)
    name = getattr(node, "name", "") or getattr(node, "label", "")
    name = name or getattr(of, "label", "") or getattr(of, "name", "")
    if hasattr(node, "field") and of is None:  # (a term on no field: none)
        return f"{kind} none"
    return f"{kind} {name!r}" if isinstance(name, str) and name else kind


def _diff(a, b, refs, at, top=False):
    """(where, a's, b's) of the innermost keyed value in which `a` and `b` differ,
    a reference to a node left to the walk (`top`: the nodes themselves)."""
    if not top and (id(a) in refs or id(b) in refs):
        return None
    if type(a) is not type(b):
        return at, a, b
    if isinstance(a, (tuple, list)):
        if len(a) != len(b):
            return at, a, b
        return next(filter(None, (_diff(x, y, refs, at) for x, y in zip(a, b))), None)
    if is_dataclass(a) and not isinstance(a, type):
        inner = (
            _diff(getattr(a, f.name), getattr(b, f.name), refs, f"{at} {f.name}")
            for f in fields(a)
            if not _unkeyed(f)
        )
        return next(filter(None, inner), None)
    if callable(a):  # (a function: the walk's digest of it decides)
        return None
    try:
        return None if bool(a == b) else (at, a, b)
    except (TypeError, ValueError):  # (an array: the walk's digests decide)
        return None


def _unhashed(walked) -> str:
    """The digest of what a class keeps that its key does not hash, node by node in
    the walk's order: each label and declared fact (`ir.nodes.DIGESTED`)."""
    return cache_key(
        [[getattr(n, f.name) for f in fields(n) if _kept(f)] for n in walked]
    )


def _moved(node, bound):
    """`node` made again (its constructor: what a node registers when made, a join's
    projection on its join, is so), each node it refers to `bound`'s. A field its
    constructor makes (`init=False`) is made by it again."""
    own = next(c for c in type(node).__mro__ if "__init__" in vars(c))
    if "__dataclass_fields__" not in vars(own):  # (a constructor not its fields')
        why = "a class makes each node again from its fields"
        what, change = type(node).__name__, "prepare it on its own (dsolve.prepare)"
        raise Refused([Refusal("setting", "dsolve.compile", what, why, change)])
    given = (f.name for f in fields(node) if f.init)
    return replace(node, **{k: _refers(getattr(node, k), bound) for k in given})


def _refers(x, bound):
    """`x` with each node it holds (itself, in a container, in a value's fields)
    `bound`'s: `x` itself where it holds none (a value is shared, not copied)."""
    if isinstance(x, Runtime):
        return Runtime(x.name, 1.0)
    if hasattr(type(x), "__identity__"):
        return bound(x)
    if type(x) in (tuple, list, set, frozenset):
        out = [_refers(e, bound) for e in x]
        same = all(a is b for a, b in zip(out, x, strict=True))
        return x if same else type(x)(out)
    if type(x) is dict:
        out = {_refers(k, bound): _refers(v, bound) for k, v in x.items()}
        pairs = zip(out.items(), x.items(), strict=True)
        same = all(a is c and b is d for (a, b), (c, d) in pairs)
        return x if same else out
    if is_dataclass(x) and not isinstance(x, type):
        out = {f.name: _refers(getattr(x, f.name), bound) for f in fields(x)}
        same = all(out[f.name] is getattr(x, f.name) for f in fields(x))
        return x if same else replace(x, **out)
    return x


__all__ = ["Declaration", "bind", "declare"]
