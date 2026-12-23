# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Binding times: when each input of a `Problem` is bound, as what moves when it does.

    STRUCTURE  fixes the plan: the families and factors, every array's shape, index
               tables, an incidence's class, the solver's route and its iteration
               count (a solve's capacity); or is bound at compile: image sizes,
               constant rows (a class's holds)
    KERNEL     specializes the generated text: an objective's and a loss's settings, a
               weight's numbers and per-observation powers, the solver's damping
    BOTH       KERNEL and STRUCTURE: bounds, a loss's rule, a depth's form, a
               reprojection's validity, an index's level, a reference's family, an
               objective's extension (its `optional` settings)
    DATA       neither: data, pixels, initial values, the precision and contract, the
               gauge's kind, the phases, the solver's tolerances and radii

What a solve may set is apart: a `TrustRegion` field's `solve` metadata
(`COMPILED_SOLVER`: the others, in field order); a weight array is DATA, fixed for its
scene. `RECORDS`: each record's attributes and their times (`NOT`: no input, a label
or computed from the others; `FIELDS`: a dataclass whose fields declare their own;
`TERMS`: a weight's terms, a number KERNEL, an array DATA, a per-observation quantity a
record; a name the record lacks: computed, read as its property). A dataclass field's
time is its own (`field(metadata={"bind": ...})`), else its owner's; a record (its
`RECORDS` record) or dataclass at a slot with a time but DATA is also its type, a family
outside its own collection its name (at a KERNEL or BOTH slot its collection and place),
a `VALUES` one value. `inputs(problem)`: (path,
time, value) of every input, the path the attribute names, dict keys and tuple positions
from the problem; fields marked `omit_default` contribute only when set away from
their default. Refused when one has no time (a type the schema does not know, an
attribute it does not name: `unbound(problem)`). `digests(problem)`: the signature,
every input but a STRUCTURE one (an array: a KERNEL or BOTH one's contents), never a
size or a data value; the fingerprint, the plan: every STRUCTURE or BOTH input and every
array's shape and dtype (a STRUCTURE or BOTH one's contents).
"""

from __future__ import annotations

import functools
import hashlib
from dataclasses import fields, is_dataclass
from types import MappingProxyType

import numpy as np

from dsolve.errors import Refusal, Refused
from dsolve.geometry import AnchoredDepth, Point3, VarType
from dsolve.geometry.transforms import Compose, Inverse, Source, describe
from dsolve.solver import TrustRegion

from . import _arrays as A
from .derived import DerivedFamily
from .family import Bounds, LandmarkFamily, Ref, VariableFamily
from .incidence import ComputedRows, Rows
from .incidence import Index, Indexed, NoLandmark, PerObservation, Star, Tracks
from .problem import FactorFamily, Problem

STRUCTURE, KERNEL, DATA, BOTH = "structure", "kernel", "data", "both"
TIMES = (STRUCTURE, KERNEL, DATA, BOTH)
NOT, FIELDS, TERMS = "not an input", "fields", "terms"
#: values, each whole: a type (in a signature by its tag), a derived family's expression
#: (by its normal form: its frames are labels)
VALUES = (VarType, AnchoredDepth, Point3, Source, Inverse, Compose)
_S, _K, _D = STRUCTURE, KERNEL, DATA
RECORDS = {
    Problem: {
        "name": NOT,
        "families": _S,
        "landmark_families": _S,
        "derived_families": _S,
        "factors": _S,
        "solver": FIELDS,
        "gauge": _S,
        "phases": _S,
        "observation_contract": _D,
        "_validated": NOT,
        "_members": NOT,  # (a recipe's maker of its class's members, `declare`)
    },
    VariableFamily: {"_problem": NOT, "name": _S, "type": _S, "init": _D}
    | {"bounds": BOTH, "_constant": _S, "image_size": _S},
    LandmarkFamily: {"_problem": NOT, "name": _S, "kind": _S, "init": _D}
    | {"host": _S, "pixel": _D, "bounds": BOTH, "ordered": _S},
    DerivedFamily: {"_problem": NOT, "name": _S, "type": _S, "expression": _S}
    | {"sources": _S, "count": _S, "chain": NOT},
    FactorFamily: {"name": _S, "objective": _K, "incidence": _S, "refs": _S}
    | {"data": _D, "loss": _K, "weight": TERMS, "math": _K},
    Star: {"landmark": _S, "edges": _S, "only_hosts": _S}
    | {"_obs": NOT, "_ranges": NOT, "_src": NOT},
    Tracks: {"landmark": _S, "landmark_rows": _S, "index_arrays": _S}
    | {"injective": _S},
    NoLandmark: {"n": _S},
    Index: {"incidence": NOT, "base": BOTH, "tables": _S},
    Ref: {"family": BOTH, "index": _S},
    ComputedRows: {
        **dict.fromkeys(ComputedRows.__dataclass_fields__, BOTH),
        "rows": _D,
        "fn": NOT,
        "formula": BOTH,
    },
    Indexed: {"table": _D, "index": _S},
    PerObservation: {"incidence": NOT, "name": _S, "power": _K, "coeff": _K},
    Bounds: {"lower": NOT, "upper": NOT, "box": BOTH},
}
_FAMILIES = (VariableFamily, LandmarkFamily, DerivedFamily)
#: the declarations walked where declared alone (`_walk`)
_DECLARED = ((LandmarkFamily, "ordered"), (Tracks, "injective"))
_HELD = ("families", "landmark_families", "derived_families")
_LEAVES = (type(None), bool, int, float, str, np.generic, type, *VALUES)


def time_of(f, owner=None) -> str | None:
    """A dataclass field's time: its own, else `owner`'s."""
    return f.metadata.get("bind", owner)


@functools.cache
def _record(cls):
    """`cls`'s `RECORDS` record: itself, a base, or its `_binds_as` record."""
    return next(
        (c for c in getattr(cls, "_binds_as", cls).__mro__ if c in RECORDS), None
    )


def _walk(path, v, t, own, out) -> None:
    rec = _record(type(v))
    if rec is not None:
        if isinstance(v, _FAMILIES) and not own:  # a reference: walked where it is held
            out.append((path, t, v if t in (KERNEL, BOTH) else v.name))
            return
        if t not in (None, DATA):
            out.append((path, t, rec))
        table, held = RECORDS[rec], rec is Problem
        items = v._asdict() if isinstance(v, tuple) else vars(v)
        # in the schema's order (a name it lacks: computed), then the names it lacks
        for k in (*table, *(k for k in items if k not in table)):
            if (tk := table.get(k)) == NOT:
                continue
            x = items[k] if k in items else getattr(v, k)
            if (rec, k) in _DECLARED and (x is False or x is np.False_ or x == ()):
                continue  # (undeclared: as before it was a field)
            if k not in table:  # an attribute the schema does not name: no time
                out.append(((*path, k), None, x))
            elif tk == TERMS:
                for i, m in enumerate(x):
                    _walk((*path, k, i), m, _K if isinstance(m, float) else _D, 0, out)
            else:
                _walk((*path, k), x, None if tk == FIELDS else tk, held, out)
    elif is_dataclass(v) and not isinstance(v, (type, Rows, *VALUES)):
        if t not in (None, DATA):
            out.append((path, t, type(v)))
        for f in fields(v):
            if f.metadata.get("omit_default") and getattr(v, f.name) == f.default:
                continue
            if (tf := time_of(f, t)) != NOT:
                _walk((*path, f.name), getattr(v, f.name), tf, 0, out)
    elif isinstance(v, (dict, MappingProxyType)):
        for k, x in v.items():
            _walk((*path, k), x, t, own, out)
    elif isinstance(v, (tuple, list)) and not A.is_array(v):
        for i, x in enumerate(v):
            _walk((*path, i), x, t, 0, out)
    else:  # a leaf: one the schema does not know has no time
        out.append((path, t if isinstance(v, _LEAVES) or A.is_array(v) else None, v))


def inputs(problem, refuse=True) -> list:
    """(path, time, value) of every input of `problem` (module docstring)."""
    out = []
    _walk((), problem, None, True, out)
    # a reference at a KERNEL or BOTH slot: its family's collection and place (a name
    # is STRUCTURE: a rename moves no text)
    held = (getattr(problem, k).values() for k in _HELD)
    at = {id(f): (k, i) for k, fs in zip(_HELD, held) for i, f in enumerate(fs)}
    for j, (p, t, v) in enumerate(out):
        if isinstance(v, _FAMILIES):
            out[j] = (p, t, at.get(id(v), v.name))
    why = "a digest reads every input at its time", "label it (problem.bindtime)"
    bad = [Refusal("setting", str(p), "no binding time", *why) for p in unbound(out)]
    if refuse and bad:
        raise Refused(bad)
    return out


def unbound(problem) -> list:
    """The paths of `problem`'s inputs without a binding time (`inputs`)."""
    got = problem if isinstance(problem, list) else inputs(problem, False)
    return [p for p, t, _ in got if t not in TIMES]


def _value(v):
    if isinstance(v, type):
        return f"{v.__module__}.{v.__qualname__}"
    if isinstance(v, VarType):
        return v.tag()
    if isinstance(v, (AnchoredDepth, Point3)):
        return f"{type(v).__name__}({v.chart.tag()})"
    if isinstance(v, (Source, Inverse, Compose)):
        return describe(v)
    return v.item() if isinstance(v, np.generic) else v


def digests(problem, sig=True, fp=True) -> tuple:
    """(signature, fingerprint) of `problem` (module docstring), hex (None: not
    asked)."""
    s, f = [], []
    for path, t, v in inputs(problem):
        # a numpy scalar is its python value, never a 0-d array
        v = v.item() if isinstance(v, np.generic) else v
        planned = t in (STRUCTURE, BOTH)
        if A.is_array(v):
            if fp:
                f.append((path, A.structure(v, contents=planned)))
            if sig and t in (KERNEL, BOTH):
                s.append((path, A.structure(v, contents=True)))
            continue
        if sig and t != STRUCTURE:
            s.append((path, _value(v)))
        if fp and planned:
            f.append((path, _value(v)))
    return tuple(
        hashlib.sha256(repr(x).encode()).hexdigest() if asked else None
        for x, asked in ((s, sig), (f, fp))
    )


#: the `TrustRegion` fields a compile binds (no `solve` metadata): refused per solve
COMPILED_SOLVER = tuple(
    f.name for f in fields(TrustRegion) if "solve" not in f.metadata
)

__all__ = [
    "BOTH",
    "COMPILED_SOLVER",
    "DATA",
    "KERNEL",
    "RECORDS",
    "STRUCTURE",
    "TIMES",
    "VALUES",
    "digests",
    "inputs",
    "time_of",
    "unbound",
]
