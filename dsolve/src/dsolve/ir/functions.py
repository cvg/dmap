# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The key of a function's formula (`function_key`) and `canon`, the canonical form of
a structural value.

A function is a residual of its inputs by position (`ir.residual`); its key is the
digest of its one symbolic run (`residual.traced`), so two functions alike in
name and settings but not in formula differ, and a rename of a parameter changes no key.
A transform expression (`dsolve.geometry.transforms`) is keyed by its normal form over
its inputs' positions (`objective.chain`).
"""

from __future__ import annotations

import enum
from dataclasses import fields, is_dataclass
from types import MappingProxyType

import numpy as np

from dsolve.factors import ArctanLoss, CauchyLoss, DeadZoneHuberLoss, HuberLoss, Objective
from dsolve.factors import CappedCauchyLoss, SoftLOneLoss, TrivialLoss
from dsolve.factors.loss import Runtime
from dsolve.geometry import VarType

from .nodes import FROM_INPUTS, At, Field, Map, Path, Space, refuse, traced
from .objective import chain

# each declared identity's class (`declared`): one class per identity in a process, so
# a key computed from one stays its
DECLARED: dict = {}
# the losses the engine defines (a user's enters by a declared identity, not its class)
LOSSES = (
    TrivialLoss,
    HuberLoss,
    SoftLOneLoss,
    CauchyLoss,
    CappedCauchyLoss,
    ArctanLoss,
    DeadZoneHuberLoss,
)
# numpy's scalar types whose `item()` is a Python bool, int or float (no longdouble)
SCALARS = frozenset(np.dtype(c).type for c in "?" + np.typecodes["AllInteger"] + "efd")


def _qual(t) -> str:
    return f"{t.__module__}.{t.__qualname__}"


def cell_value(cell, missing):
    """A closure cell's value, or `missing` where the cell is empty."""
    try:
        return cell.cell_contents
    except ValueError:
        return missing


def closure_cells(fn) -> list:
    """The occupied closure cells, by index; shared with capture's object walk."""
    missing = object()
    return [
        (i, value)
        for i, cell in enumerate(fn.__closure__ or ())
        if (value := cell_value(cell, missing)) is not missing
    ]


def function_key(node) -> tuple:
    """The formula of `node`'s function over its inputs (module docstring); never a
    parameter's name."""
    form = chain(node.fn)
    if form is not None:
        return ("transform", form)
    return ("function", traced(node).digest)


def check_inputs(fn, inputs: tuple, owner) -> None:
    """Each objective role's field has a type the role binds (`Role.binds`)."""
    if not isinstance(fn, Objective):
        return
    landmark = next((a.field.kind for a in inputs if hasattr(a.field, "kind")), None)
    for role, a in zip(fn.roles_for(landmark), inputs):  # its roles come first
        t = a.field.type
        if not role.binds(t):
            refuse(
                "role",
                owner,
                f"{role.name}: {t.tag() if isinstance(t, VarType) else t}",
                f"the role reads a {role.describe()}",
                "read a field of the role's type",
            )


def _ours(t) -> bool:
    return t.__module__.split(".")[0] == "dsolve"


def _fields(x) -> tuple:
    return tuple((f.name, canon(getattr(x, f.name))) for f in fields(x))


def declares(x) -> bool:
    """Whether `x`'s class declares its identity: a class attribute `identity` of its
    own (a subclass inherits none)."""
    return "identity" in vars(type(x))


def _state(t) -> set:
    """The attributes `t`'s instances hold outside a `__dict__`: every class's slots."""
    out = set()
    for c in t.__mro__:
        slots = vars(c).get("__slots__", ())
        out |= {slots} if isinstance(slots, str) else set(slots)
    return out - {"__weakref__"}


def declared(x) -> tuple:
    """The key of `x`, whose class declares its identity: (identity, its fields). The
    class is a frozen dataclass whose instances hold nothing but its fields (slotted),
    the one class of its identity (dsolve's own under "dsolve."), and its fields canon's;
    refused otherwise."""
    t = type(x)
    ident = vars(t)["identity"] if declares(x) else None
    key = ("declared", ident, _fields(x)) if is_dataclass(t) else None
    ok = key is not None and t.__dataclass_params__.frozen and type(ident) is str
    ok = ok and not hasattr(x, "__dict__") and _state(t) <= {f.name for f in fields(t)}
    ok = ok and ident.startswith("dsolve.") == _ours(t)
    taken = DECLARED.setdefault(ident, t) if ok else t
    if not ok or taken is not t:
        refuse(
            "not_built",
            _qual(t),
            f"identity {ident!r}" + (f", taken by {_qual(taken)}" if ok else ""),
            "a type, manifold or value enters a key by its class's declared identity: "
            "a frozen, slotted dataclass holding only its fields, one class per "
            "identity",
            "declare `identity` on the class, as @dataclass(frozen=True, slots=True)",
        )
    return key


def canon(x):
    """`x` in the key's closed encoding, each kind under its own tag: None, a bool, an
    int, a str, bytes, a float (its exact bits, one NaN; a numpy scalar: dtype, value),
    a sequence, a mapping with str keys (sorted), a numpy dtype, `FROM_INPUTS`, a member
    of a dsolve enum, a loss (its settings and formula's digest), a variable type (its
    class's and its manifold's declared identities, `declared`), a value of a class
    declaring its identity, and a frozen, non-callable dataclass of dsolve's modules (by
    its class and fields). Anything else is refused: a function enters a key only
    through `function_key`, a node through its number, a value through the inputs. Each
    type is exact (a subclass is none): a numpy scalar of `SCALARS`, a dtype of one
    bool, int or float (no fields, subarray or metadata), a loss of `LOSSES`."""
    t = type(x)
    if x is None or t in (bool, int, str, bytes):
        return (t.__name__, x)
    if t is float:
        return ("float", "nan" if x != x else x.hex())
    if t in SCALARS:
        return ("np", x.dtype.str, canon(x.item()))
    if t in (tuple, list):
        return ("seq", tuple(map(canon, x)))
    if t in (dict, MappingProxyType) and all(type(k) is str for k in x):
        return ("mapping", tuple((k, canon(x[k])) for k in sorted(x)))
    if isinstance(x, np.dtype) and x.kind in "biuf":  # numpy's DTypes: no subclass
        if (x.fields, x.subdtype, x.metadata) == (None, None, None):
            return ("dtype", x.str)
    if x is FROM_INPUTS:
        return ("at_bind",)
    if isinstance(x, enum.Enum) and _ours(t):
        return ("enum", _qual(t), x.name)
    if t is Runtime:
        return ("Runtime", x.name)
    if t in LOSSES:
        return ("loss", canon(x.describe()))
    if isinstance(x, VarType):  # its class's and its manifold's identities
        try:
            ops = x.ops
        except ValueError:  # no manifold for its kind
            refuse("not_built", x.tag(), "a type", "no manifold", "give it ops")
        return ("type", declared(x), declared(ops))
    if isinstance(x, (Space, Map, Field, Path, At)):
        refuse(
            "index",
            x,
            "a node in a value",
            "a node enters a key by its number",
            "read it as an input",
        )
    if declares(x):
        return declared(x)
    if is_dataclass(x) and t.__dataclass_params__.frozen and _ours(t):
        return ("dataclass", _qual(t), _fields(x))
    return refuse(
        "data",
        repr(x),
        f"a {t.__name__} in the structure",
        "a key holds None, bool, int, float, str, bytes, sequences, str-keyed "
        "mappings, dtypes, dsolve enums, losses, the engine's types and dsolve's frozen "
        "dataclasses",
        "supply values as inputs",
    )
