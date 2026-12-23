# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The cover pass: a region's nodes as runs, each the nodes one implementation executes
as one (`implementations.Implementation.covers`).

    cover(at, schedule, device=False, *, candidates=None, prefer=None)
        -> {rate: (Run, ...)}
    Run(nodes, implementation, why, source, at)   `at`: its place in the rate's nodes
    placed(covers, regions, sources=None)   {(phase, rate, place): implementation}
    requested(prefer, impl)   True: a request names the implementation on its run
    hold(at, runs, prefer)   a request's node run by another's proposal: refused
    exchanged(runs)   a Solve of another implementation's fp32 factor, its kind
                      undeclared: refused
    unserved(schedule, impls, arch=None)   why the runs `impls` do not serve `schedule`

At each node of a rate's list, leftmost first: the run `prefer` names when its
implementation accepts it, else the longest run an implementation accepts, the
registry's order among equals (a generator's before the torch one). A
cover's first kind is matched by the node there or, where the rest of the cover starts
there, by the one node of a slower rate that names a buffer the node there names: a
back-substitution's rows are its Linearize's, which a kernel computes again (they are
stored past no chunk). The schedule's `Execution.unfused` names the covers switched
off, its `ordered` the implementations whose programs share a sum (`Implementation
.ordered`, on `arch`): under an ordered execution one whose sums run in the
hardware's order is not tried, and one a strict preference names is refused by name
(an ordered one under an unordered execution is not tried either, and a strict
preference naming it is `select.covered`'s refusal). A strict preference is a
request (`hold`): at each place its kinds match, each node is run by the class it
names (any cover of it), by a request's run or by an implementation offered unasked
(the rule's choice, as without the request). Refused, naming both: a run a non-strict
preference names (a default's, a companion's), another class's cover offered on request
(what named that class brought it). `why`: what each longer cover
said of the run's first node. `honoured(schedule, covers)` refuses an option no run
honours. `device`: no
torch implementation, and a node no other implementation runs is refused by name.
`candidates`: the implementations tried, in order, in the registry's place (none
offered on request). `prefer`: {run name:
(implementation name, or `name@version` for that version alone, its source, strict)},
strict: a refusal of the named one is the cover's (a hint's), else the rule decides (a
default's). `requested(prefer, impl)`: a strict entry names `impl` on its run (a
request), the one question a row-form stage's admission asks (`Implementation
.admits`). `source`: why
the run's implementation was chosen,
EXPLAIN's: the preference's, "derived" (one implementation covers the node) or
"default" (the rule among several).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from enum import Enum

from ...errors import Collector, Refusal, Refused
from ...solver.linear import policy_type
from dsolve.compiler.registry import Implementation, registered
from .buffers import named as _buffers
from .nodes import ENTRY, Assemble, Damp, Factorize, Map, Solve
from .schedule import FactorKind, System


@dataclass(frozen=True)
class Run:
    nodes: tuple
    implementation: Implementation
    why: str = ""
    source: str = ""
    at: int = 0  # (the place of its first node of the rate's: one borrowed is not)

    via: str = ""  # the implementation that assigned this node

    @property
    def name(self) -> str:
        return "+".join(type(n).__name__ for n in self.nodes)


def _named(node) -> set:
    """The buffers `node` names, the loop's numbers apart."""
    out = []
    for f in dataclasses.fields(node):
        _buffers(getattr(node, f.name), out, numbers=False)
    return set(out)


def _match(kinds: tuple, nodes: tuple, i: int, slow: list) -> tuple | None:
    """The nodes `kinds` covers at `nodes[i]` (module docstring), or None."""
    here = tuple(nodes[i : i + len(kinds)])
    if tuple(map(type, here)) == kinds:
        return here
    rest = here[: len(kinds) - 1]
    if len(kinds) < 2 or tuple(map(type, rest)) != kinds[1:]:
        return None
    reads = _named(nodes[i])
    lead = [p for p in slow if type(p) is kinds[0] and _named(p) & reads]
    return (lead[0], *rest) if len(lead) == 1 else None


def _off(schedule):
    """(option, value, default) per field of `schedule`, its execution and storage off
    its default (the field's, its section's as made, a field's "proposes")."""
    for x in (schedule, schedule.execution, schedule.storage):
        for f in dataclasses.fields(x):
            v, at = getattr(x, f.name), f"{type(x).__name__}.{f.name}"
            made = getattr(type(x)(), f.name)  # (a default ruled as made: `ordered`)
            free = (f.default, made, *f.metadata.get("proposes", ()))
            if f.name not in ("execution", "storage") and v not in free:
                yield at, v, f.default


def reader(impl: Implementation, at: str) -> bool:
    """Whether a run of `impl` reads `at`: the reduced square `lower`'s rank-2 ports."""
    square = (Map, Assemble, Damp, Factorize)
    return at != "Storage.reduced" or any(k in square for k in impl.covers)


def stored(impl: Implementation, storage) -> bool:
    """Whether `impl` declares the reduced `storage` (none declared: dense)."""
    said = [vs for a, vs in impl.honours if a == "Storage.reduced"] or [(System.DENSE,)]
    return any(vs is None or storage in vs for vs in said)


def _verdict(at, v, impls, final=False) -> str | None:
    """None where a run of `impls` that reads `at` honours `at`=`v` (`final`, the
    structure's runs: or none reads it, nothing is stored), else why."""
    read = [i for i in impls if reader(i, at)]
    said = [(i, vs) for i in read for a, vs in i.honours if a == at]
    if (read or not final) and not any(vs is None or v in vs for _, vs in said):
        no = {i.named for i, _ in said}
        how = "not a value declared by" if no else "honoured by none of"
        return f"{how} [{', '.join(sorted(no or {i.named for i in impls}))}]"


def honoured(schedule, covers) -> None:
    """Refuse by name each option of `schedule` `_verdict` refuses on `covers`."""
    impls = {x.implementation for c in covers for on in c for x in c[on]}
    out = Collector()
    for at, v, default in _off(schedule):
        if why := _verdict(at, v, impls, final=True):
            out.add("not_built", at, repr(v), why, f"drop it ({default!r})")
    out.raise_any()


def exchanged(runs) -> None:
    """Refuse by name a Solve run that reads an fp32 factor where its implementation
    does not declare the factor's kind (`_verdict`, `Execution.factor`), whichever
    run made it: the factor's guard status travels with it (`torch.factorize`)."""
    every, out = [x for on in runs for x in runs[on]], Collector()
    makes = {n.out: x for x in every for n in x.nodes if isinstance(n, Factorize)}
    for x, n in ((r, n) for r in every for n in r.nodes if isinstance(n, Solve)):
        kind, by, at = n.factor.port.kind, makes[n.factor], [x.implementation]
        fp32 = policy_type(kind).fp32_factor
        if fp32 and (no := _verdict("Execution.factor", FactorKind(kind), at)):
            what = f"{kind} from {by.implementation.named} for {x.name}"
            why = f"{no}, and its guard status travels with the factor"
            change = "declare it, or Execution(factor=FactorKind.CHOL64)"
            out.add("not_built", "Execution.factor", what, why, change)
    out.raise_any()


def unserved(schedule, impls, arch=None) -> str | None:
    """Why runs `impls` do not serve `schedule`, off their declarations (None: they
    do): one the cover does not try (`ordered` on `arch`, `Execution.unfused`), an
    option `honoured` refuses on those the storage rule keeps (the rule's: unread)."""
    ex = schedule.execution
    for i in sorted(impls, key=lambda i: i.named):
        run = "+".join(k.__name__ for k in i.covers)
        if _ordered(i, arch) not in (None, ex.ordered) or run in ex.unfused:
            asked = f"Execution.ordered={ex.ordered}, unfused={list(ex.unfused)}"
            return f"{i.named} on {run} is not tried under {asked}"
    storage = schedule.storage.reduced or System.DENSE
    kept = [i for i in impls if not reader(i, "Storage.reduced") or stored(i, storage)]
    for at, v, _ in _off(schedule):
        if why := _verdict(at, v, kept):
            return f"{at}={(v.name.lower() if isinstance(v, Enum) else v)!r} is {why}"
    return None


def _ordered(impl: Implementation, arch):
    return impl.ordered(arch) if callable(impl.ordered) else impl.ordered


def requested(prefer, impl: Implementation) -> bool | None:
    """Whether a request names `impl` on its run: True where a strict entry of
    `prefer` does (a hint's `use`), False where an entry that is none does (a record
    row's, a companion's, a default's: proposals), None where no entry names it (the
    rule chose it). The one request test: a row-form stage's admission
    (`Implementation.admits`) and a request's hold (`hold`) both read it."""
    want = prefer.get("+".join(k.__name__ for k in impl.covers), ())
    return want[2] if want[:1] in ((impl.name,), (impl.named,)) else None


def cover(
    at,
    schedule,
    device=False,
    *,
    candidates=None,
    prefer=None,
    arch=None,
    forbid=(),
    env=None,
) -> dict:
    ex, slow, out, prefer = schedule.execution, [], {}, prefer or {}
    storage = schedule.storage.reduced or System.DENSE
    every = registered(not device) if candidates is None else candidates
    assigned = {}
    for policy in every:
        if policy.assign and requested(prefer, policy):
            for node, impl in policy.assign(at, prefer, env):
                assigned[node] = (policy, impl)
    every = [i for i in every if i.assign is None]
    late = [i for i in every if _ordered(i, arch) not in (None, ex.ordered)]
    every = [i for i in every if i not in late]
    unordered = late if ex.ordered else []  # (the hardware's order: refused by name)
    for on, nodes in at.items():
        runs, i = [], 0
        while i < len(nodes):
            best, said, matched, named = None, [], 0, None
            for impl in unordered:
                run = _match(impl.covers, nodes, i, slow)
                r = run and Run(run, impl)
                want = prefer.get(r.name, ()) if r else ()
                if want[:1] in ((impl.name,), (impl.named,)) and want[2]:
                    why = (
                        "its programs share sums in the hardware's order "
                        "(Implementation.ordered = False): an ordered execution "
                        "runs each in a fixed order (Execution.ordered, deterministic)"
                    )
                    change = "drop the hint, or run unordered (Execution.ordered)"
                    asked = f"{want[1]} for {r.name}"
                    raise Refused(
                        [Refusal("not_built", impl.named, asked, why, change)]
                    )
            assignment = assigned.pop(nodes[i], None)
            if assignment:
                policy, impl = assignment
                run = "+".join(k.__name__ for k in impl.covers)
                want = prefer.get(run)
                order = _ordered(impl, arch)
                if impl.name in forbid or order not in (None, ex.ordered):
                    why = f"{impl.name} conflicts with forbid or Execution.ordered"
                    _assignment_refused(policy, run, why)
                if want and want[2] and want[0] not in (policy.name, impl.name):
                    _assignment_refused(policy, run, f"already requested on {want[0]}")
            for impl in (assignment[1],) if assignment else every:
                run = _match(impl.covers, nodes, i, slow)
                matched += run is not None
                if run is None:
                    continue
                r = Run(run, impl)
                want = prefer.get(r.name, ())
                mine = want[:1] in ((impl.name,), (impl.named,))
                if best is not None and not mine:
                    if named is not None or len(run) <= len(best.nodes):
                        continue
                off = r.name in ex.unfused and "switched off (Execution.unfused)"
                square = reader(impl, "Storage.reduced") and not stored(impl, storage)
                why = (
                    off
                    or (square and f"does not honour Storage.reduced={storage.value!r}")
                    or impl.admits(run, requested(prefer, impl) is True)
                )
                if why and mine and want[2]:
                    change = "drop the hint, or change what the run reads"
                    asked = f"{want[1]} for {r.name}"
                    raise Refused(
                        [Refusal("not_built", impl.named, asked, why, change)]
                    )
                if why:
                    said.append(f"{impl.named} {r.name}: {why}")
                else:
                    best, named = r, want[1] if mine else named
            if assignment:
                if best is None:
                    why = "; ".join(said) or "the assigned run does not match"
                    _assignment_refused(policy, impl.name, why)
                best = dataclasses.replace(best, via=policy.name)
                named = f"hint use={policy.name}"
            if best is None:
                kind = type(nodes[i]).__name__
                why = "; ".join(said) or "no implementation of a device covers it"
                if order := [x.named for x in late if _match(x.covers, nodes, i, slow)]:
                    why += f" ({order}: Execution.ordered={ex.ordered} is not theirs)"
                change = "solve with device='cpu'"
                raise Refused([Refusal("not_built", kind, "a run", why, change)])
            source = named or ("derived" if matched == 1 else "default")
            ran = dict(why="; ".join(said), source=source, at=i)
            runs.append(dataclasses.replace(best, **ran))
            i += len(best.nodes) - (best.nodes[0] is not nodes[i])
        out[on], slow = tuple(runs), slow + list(nodes) * (on is not ENTRY)
    for node, (policy, impl) in assigned.items():
        why = f"another run covers the assigned {type(node).__name__}"
        _assignment_refused(policy, impl.name, why)
    return out


def _assignment_refused(policy, run, why):
    change = "drop the assembly hint or its conflicting request"
    raise Refused([Refusal("not_built", policy.name, run, why, change)])


def hold(at, runs, prefer) -> None:
    """Refuse the cover `runs` of the region `at` where a node of a place a request's
    kinds match is not the request's to hold (module docstring)."""
    slow = []
    for on, nodes in at.items():
        kinds = {type(n).__name__: type(n) for n in (*slow, *nodes)}
        by = {
            x.at + j: x
            for x in runs[on]
            for j in range(len(x.nodes) - (x.nodes[0] is not nodes[x.at]))
        }
        for name, (used, source, strict) in prefer.items():
            want = tuple(kinds.get(k) for k in name.split("+"))
            for j in range(len(nodes) * strict):
                here = _match(want, nodes, j, slow) or ()
                for k in range(len(here) - (bool(here) and here[0] is not nodes[j])):
                    x, named = by[j + k], requested(prefer, by[j + k].implementation)
                    rule, impl = named is None, x.implementation  # (the rule chose it)
                    theirs = impl.name == used.partition("@")[0]
                    if (
                        named
                        or x.via == used
                        or (rule and theirs)
                        or (rule and not impl.on_request)
                    ):
                        continue  # (a request's run, its class's, one offered unasked)
                    why = f"{x.implementation.named} {x.name} [{x.source}] runs its"
                    why += f" {on.value} node {j + k}"
                    change = "drop the hint, or what runs there"
                    asked = f"{source} for {name}"
                    raise Refused([Refusal("not_built", used, asked, why, change)])
        slow += list(nodes) * (on is not ENTRY)


def placed(covers, regions, sources=None) -> dict:
    """{(phase, rate, place): implementation} of each node a run of `covers` (of the
    `regions`) whose source is one of `sources` (None: any) runs, a node at its place
    in its rate's nodes (one borrowed from a slower rate is that rate's)."""
    return {
        (k, on.value, x.at + j): x.implementation.named
        for k, (c, region) in enumerate(zip(covers, regions, strict=True))
        for on in c
        for x in c[on]
        if sources is None or x.source in sources
        for j in range(len(x.nodes) - (x.nodes[0] is not region[on][x.at]))
    }
