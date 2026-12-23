# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Ordered eliminations: each eliminated field's kind and every reader of it.

A schedule eliminates its fields innermost first. A field that stands before another
eliminated field in some factor is eliminated in ROW form, inside each observation's
own rows, in every factor that reads it. Any other field is an ACCUMULATED stage: the
pivot, which sums over its observations. The order CLAIMS the kind from structure
alone (a plan holds no size and no value). `certify` PROVES a row-form claim on the
checked inputs: over every reader of the field, across factors, a row is read by at
most one observation. The proof reads tables alone (`Certificate.tables`), never a
value or a datum: it holds for every solve of the inputs it ran on. A request is
fields of the problem, each named once: anything else is refused before any
analysis.

    order(pb, asked)                -> ((Ownership, ...), [Refusal, ...])
    nested(pb, pivots)              -> the row-form fields AUTO adds beside `pivots`
    certify(checked_inputs, owners, trusted=False) -> (Certificate, ...), or Refused

`asked` is a schedule's request: None (the analysis's rule: every field of a landmark
chart it can eliminate, each a pivot), AUTO (the same, and each variable nested in one
of them), TABLES (only those reached through an injective table path), or the fields
in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from dsolve.errors import Collector, Refusal

from .. import types
from ..nodes import Data, Factor, Field, Landmark, Var, where
from .support import eliminable, elimination, readers

AUTO = "auto"
TABLES = "tables"
Kind = Enum("Kind", "ROW ACCUMULATED")


@dataclass(frozen=True, eq=False)
class Ownership:
    """One eliminated `field`, its `kind`, and `readers`: every resolved read of it,
    ((factor, its input's position (None: a weight term), the leaf), ...)."""

    field: object
    kind: Kind
    readers: tuple


@dataclass(frozen=True, eq=False)
class Certificate:
    """A row-form ownership proved on checked inputs: `fan_in`, the most observations
    that read one row of its field (at most 1), and `tables`, the stored maps it
    read (a join's projection reads the maps of the join's keys)."""

    owner: Ownership
    fan_in: int
    tables: tuple


def _row(field, got) -> list:
    """Why `field` cannot be eliminated in row form over its readers `got`."""
    out, change = [], "retain it, or eliminate it last"
    if not isinstance(field, (Var, Landmark)) or not types.tangent(field.type):
        why = "a row-form stage eliminates a variable's tangent"
        what = f"a {type(field).__name__} of no tangent"
        return [Refusal("landmark", where(field), what, why, change)]
    for fac in dict.fromkeys(f for f, _, _ in got):
        at = [i for f, i, _ in got if f is fac]
        if len(at) > 1:
            what = f"{where(fac)} reads it {len(at)} times"
            why = "an observation reads its row-form field once"
            out.append(Refusal("landmark", where(field), what, why, change))
        for i in at:
            if i is None or fac.inputs[i].field is not field:
                via = "a weight term" if i is None else where(fac.inputs[i].field)
                what = f"{where(fac)} reads it through {via}"
                why = "a row-form stage reads its field at an input of its own"
                out.append(Refusal("not_built", where(field), what, why, change))
    return out


def _asked(pb, fields) -> list:
    """Why `fields` is no request: each a field of `pb`, named once."""
    out, mine, seen = [], {id(n) for n in pb.nodes}, set()
    why = "a schedule eliminates fields of its problem, each once"
    for f in fields:
        if not isinstance(f, Field) or id(f) not in mine:
            what, change = f"{where(f)}, no field of the problem", "name its fields"
        elif id(f) in seen:
            what, change = f"{where(f)} twice", "name it once"
        else:
            seen.add(id(f))
            continue
        out.append(Refusal("setting", "Schedule.eliminate", what, why, change))
    return out


def _claim(pb, fields) -> tuple:
    """`fields` (innermost first) as ownerships, the row-form ones first in the order
    given, then the pivots in declaration order. With them, why a row-form claim
    cannot stand."""
    at = {f: i for i, f in enumerate(fields)}
    got, inner = {f: readers(pb, f) for f in at}, set()
    for fac in pb.of(Factor):
        seen = sorted((f for f in at if any(r[0] is fac for r in got[f])), key=at.get)
        inner.update(seen[:-1])
    rows = [f for f in at if f in inner]
    pivots = sorted((f for f in at if f not in inner), key=pb.nodes.index)
    kinds = [(f, Kind.ROW) for f in rows] + [(f, Kind.ACCUMULATED) for f in pivots]
    refused = [r for f in rows for r in _row(f, got[f])]
    return tuple(Ownership(f, k, got[f]) for f, k in kinds), refused


def _pivot(field) -> tuple:
    """The pivot width `eliminable` is asked of `field`: its own tangent."""
    return (types.tangent(field.type),) if isinstance(field, (Var, Landmark)) else ()


def nested(pb, pivots, *, tables=False) -> tuple:
    """The variables AUTO eliminates in row form beside `pivots`: each read by one
    factor alone, once, at an input of its own along maps each declared injective
    (none: its own row), where that factor reads one of `pivots`. With `tables`,
    require a nonempty path to the variable."""
    out = []
    for v in pb.of(Var):
        got = readers(pb, v)
        if v in pivots or len(got) != 1 or not types.tangent(v.type):
            continue
        fac, i, x = got[0]
        own = i is not None and fac.inputs[i].field is v
        beside = any(r[0] is fac for p in pivots for r in readers(pb, p))
        maps = x.path.maps
        if (
            own
            and beside
            and (maps or not tables)
            and all(m.is_injective for m in maps)
        ):
            out.append(v)
    return tuple(out)


def order(pb, asked=None) -> tuple:
    """The request `asked` (module docstring) as ownerships, innermost first, and why
    it cannot be served. A pivot `eliminable` refuses is no ownership: under None and
    the automatic requests it stays in the reduced system. An explicit field request
    reports the refusal."""
    if asked is None or asked in (AUTO, TABLES):
        fields = sorted(elimination(pb), key=pb.nodes.index)
        ok = [f for f in fields if not eliminable(pb, f, _pivot(f), eliminated=fields)]
        if asked is None:
            return tuple(Ownership(f, Kind.ACCUMULATED, readers(pb, f)) for f in ok), []
        asked = (*nested(pb, ok, tables=asked == TABLES), *ok)
    elif isinstance(asked, str):
        why = "a schedule eliminates fields in order, innermost first"
        change = f"name them, or pass {AUTO!r} or None"
        return (), [Refusal("setting", "Schedule.eliminate", repr(asked), why, change)]
    elif refused := _asked(pb, asked):
        return (), refused
    owners, refused = _claim(pb, asked)
    pivots = [o.field for o in owners if o.kind is Kind.ACCUMULATED]
    why = {f: eliminable(pb, f, _pivot(f), eliminated=pivots) for f in pivots}
    refused += [r for r in why.values() if r is not None]
    return tuple(o for o in owners if why.get(o.field) is None), refused


def _stored(maps):
    """The stored maps resolving `maps` reads."""
    for m in maps:
        if not m.of:
            yield m
            continue
        for key in m.of[0].on:
            for path in key:
                yield from _stored(path.maps)


def _alone(fac, field) -> bool:
    """`fac` reads no field but `field` and data: a prior on it."""
    return all(a.field is field or isinstance(a.field, Data) for a in fac.inputs)


def certify(checked_inputs, owners, trusted=False) -> tuple:
    """Each row-form ownership of `owners` proved on `checked_inputs` (module
    docstring). They are refused together, each with a row and the number of
    observations that read it.

    The cost, once a preparation and for a row-form field alone (no other owner
    reads an input): one int64 count over the field's rows, one more where a
    factor reads the field alone, and one pass over each reader's stored maps
    (`CheckedInputs.fan_in`: an int64 index an observation, one map's own table
    as it is stored). A reader through a join's projection is counted over the
    join's keys (`CheckedInputs.pairs`: one sort of a side's keys, int64 arrays
    of the two sides' rows). No row of the join is made. `trusted` (a class's
    scene): a field's one reader through maps its recipe declares injective alone
    reads each row once, as declared (no row of those maps read)."""
    out, done = Collector(), []
    for o in owners:
        if o.kind is not Kind.ROW:
            continue
        count = np.zeros(checked_inputs.size(o.field.space), np.int64)
        lone, priors, tables = np.zeros((), np.int64), [], []
        for fac, _, x in o.readers:
            # (no map: its own row, one observation a row. So a declared one's)
            maps, sole = x.path.maps, trusted and len(o.readers) == 1
            declared = sole and all(m.declared_injective for m in maps)
            got = checked_inputs.fan_in(x.path) if maps and not declared else 1
            count += got
            if _alone(fac, o.field):
                lone, priors = lone + got, [*priors, where(fac)]
            tables += _stored(x.path.maps)
        most = int(count.max(initial=0))
        if most > 1:
            row = int(count.argmax())
            what = f"row {row} is read by {most} observations"
            if most - int(np.broadcast_to(lone, count.shape)[row]) <= 1:
                names = ", ".join(dict.fromkeys(priors))
                why = (
                    f"{names} reads the field alone: a prior on a row-form field is "
                    "a direct block of its stage, which is not built"
                )
                change = "retain the field, or leave the prior out"
                out.add("not_built", where(o.field), what, why, change)
            else:
                why = (
                    "a row-form stage owns each row in one observation (an "
                    "accumulated stage before the pivot is not built)"
                )
                change = "give each observation its own row, or retain the field"
                out.add("landmark", where(o.field), what, why, change)
        done.append(Certificate(o, most, tuple(dict.fromkeys(tables))))
    out.raise_any()
    return tuple(done)
