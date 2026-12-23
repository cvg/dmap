# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A class's members: the forms its kernels are built for, each learned from its own
formal scene. Every site whose kernels depend on a fact of the scene
calls `fact(site, key, value, kind)` with the subject of the fact. While a member is
open (its formal scene's admission) it records the value, its `general` one where the
member forces one. Sealed, the served members are narrowed to those whose
recorded value covers the scene's at that key, the scene's own value first. For "off",
a reason or False covers any (the general form), "subset" (stable, folded columns) and
"superset" (adding columns, meeting pairs) by their sets, "affine" "start" covers True,
"order" any order of the same entries (the back-substitution's factors), "prefer" any
(every form is correct, a missing preference takes the scene's own value). A scene no
member covers is refused by name. A scene's members are first chosen at its bind from
its sizes alone (`select`). The guard against a site that calls no `fact` is a
matrix test of the development tree: its scenes build nothing."""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial

from ...errors import Refusal, Refused
from ...ir.inputs import PREFERENCE
from ...problem import arrays as A
from ...problem.bindtime import inputs

_SERVED = ContextVar("dsolve.members", default=None)
#: the 64-bit index member's values: no 31-bit narrowing at any site
INDEX64 = {"tables.narrow": False}
INDEX64.update(
    dict.fromkeys(
        ("fold.index32", "fold.address32", "schur.walk32"),
        "the 64-bit index member",
    )
)
#: a 32-bit member's scenes: every array of fewer entries (`select`)
ENTRIES = 2**31
WIDEN = "compile a class with 64-bit index members"


@dataclass(frozen=True)
class WidthRefusal(Refusal):
    """The index-width admission's refusal, made here alone (`select`'s entries, a
    site `INDEX64` widens): a class compiled with its 64-bit members lifts it."""


def wide(member) -> bool:
    """Whether `member` narrows no index (`INDEX64`): it serves any entry count."""
    return "tables.narrow" in member.general


def widens(refused) -> bool:
    """Whether `refused` is the index-width admission alone (`select`'s entries,
    a site `INDEX64` widens), the one refusal a 64-bit member lifts."""
    return all(isinstance(r, WidthRefusal) for r in refused.refusals)


def _on(v) -> bool:
    return v is None or v is True


def _same(kind, a, b) -> bool:
    return _on(a) == _on(b) if kind == "off" else a == b


def _covers(kind, mine, theirs) -> bool:
    if kind == "off":
        return not _on(mine) or _on(theirs)
    if kind in ("subset", "superset"):
        a, b = set(mine), set(theirs)
        return a <= b if kind == "subset" else a >= b
    if kind == "order":
        return sorted(mine) == sorted(theirs)
    if kind == "prefer":
        return True
    return mine == theirs or (kind == "affine" and mine == "start" and theirs is True)


class Member:
    """`name`; `general`: {site: the value it is built with}, forced at its formal
    scene; `rows`: {family: the row count its scenes have} (`select`); `seen`:
    {(site, key): the value its formal scene took}, of the site's cover `kind`."""

    def __init__(self, name, general=None, rows=None):
        self.name, self.general, self.seen, self.open = name, general or {}, {}, True
        self.kinds, self.rows = {}, rows or {}

    def fresh(self) -> "Member":
        """This member before any scene recorded it: each class built gets its own."""
        return Member(self.name, dict(self.general), dict(self.rows))


def select(members, problem, key="") -> list:
    """The `members` a scene's sizes admit, read at its bind (no value): its
    families' row counts a member's `rows` names, and fewer than `ENTRIES` entries in
    every array for a member that narrows its indices. None: refused by name."""
    if not hasattr(problem, "families"):  # (an IR scene: no family a member names)
        why = f"the sealed class {key}'s members are chosen by its recipe's families"
        change = "prepare the recipe's problem, or the IR scene alone (dsolve.prepare)"
        raise Refused([Refusal("setting", f"class {key}", "an IR scene", why, change)])
    rows = {k: f.count for k, f in problem.families.items()}
    sizes = (
        math.prod(A.shape(v)) for _, _, v in inputs(problem, False) if A.is_array(v)
    )
    most = max(sizes, default=0)
    sized = [m for m in members if all(rows.get(k) == n for k, n in m.rows.items())]
    can = [m for m in sized if wide(m) or most < ENTRIES]
    if not can:
        why = f"no member of the sealed class {key} has its sizes"
        change = "compile a class whose formal scenes have them, or prepare it alone"
        change = WIDEN if sized else change  # (its rows served, its entries not)
        what = f"rows {rows}, {most} entries"
        at = "not_built", f"class {key}", what, why, change
        raise Refused([(WidthRefusal if sized else Refusal)(*at)])
    return can


@dataclass(frozen=True)
class Formal:
    """A recipe's members (`Declaration.members`): their `names` in order, the store's
    key of them (`runtime.compiled_class.stored`), and `make(problem)`, each with its formal
    scene, which takes the declared `problem`'s settings (`declare`). No `make`: the
    recipe states none for its problem, `why` (said on the class, `Class.unsealed`).
    With `eager`, compile learns every member missing from the store. Otherwise
    each scene warms only the members its sizes select."""

    names: tuple
    make: object
    why: str = ""
    eager: bool = False


def building() -> bool:
    """A member is open: its formal scene builds its own forms alone."""
    served = _SERVED.get()
    return served is not None and any(m.open for m in served.members)


class Serving:
    """The sites see `members` (the open one records), of the class `key`: one
    prepare's, entered at each of its phases (its bind, its allocation), the members
    narrowed by the facts of the scene."""

    def __init__(self, members, key=""):
        self.members, self.key = list(members), key
        self.prefer = partial(fact, kind="prefer")


@contextmanager
def member_scope(served=None):
    """Install this admission's members and input preference until it exits."""
    token = _SERVED.set(served)
    preference = PREFERENCE.set(served.prefer if served is not None else None)
    try:
        yield
    finally:
        PREFERENCE.reset(preference)
        _SERVED.reset(token)


def declared(site):
    """Whether the serving member explicitly supplies this fact, not an inference."""
    served = _SERVED.get()
    return served is not None and any(site in m.general for m in served.members)


def fact(site, key, value, kind="equal", *, covers=None, check=""):
    """Select a recorded form; an optional cover checks it against current tables."""
    served = _SERVED.get()
    if served is None:
        return value
    record = site, key
    for m in (m for m in served.members if m.open):
        value = m.general[site] if site in m.general else value
        if m.seen.setdefault(record, value) != value:
            raise ValueError(f"conflicting formal values for {site} at {key!r}")
        m.kinds[site] = kind
        return value
    mine = [
        (m, m.seen[record] if record in m.seen else value)
        for m in served.members
        if record in m.seen or kind == "prefer"
    ]
    can = [
        (m, v)
        for m, v in mine
        if record not in m.seen
        or (covers(v, m) if covers else _covers(m.kinds[site], v, value))
    ]
    if not can:
        if kind == "prefer":
            return value
        held = sorted({repr(v) for _, v in mine}) or ["no such site"]
        why = f"no member of the sealed class {served.key} covers it (they hold {held})"
        if check:
            why += "; failed " + check
        change = (
            "compile a class whose formal scenes take this form, or prepare it alone"
        )
        change = WIDEN if site in INDEX64 else change  # (an index width: `widens`)
        at = "not_built", f"class {served.key}", f"{site} {value!r}", why, change
        raise Refused([(WidthRefusal if site in INDEX64 else Refusal)(*at)])
    best = next((v for _, v in can if _same(kind, v, value)), can[0][1])
    served.members = [m for m, v in can if _same(kind, v, best)]
    return value if _same(kind, best, value) else best
