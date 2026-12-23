# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A kernel IR's form: what a class's menu finds a later scene's kernel by, before any
text is printed (`compiled.Menu`).

    forms(ir) -> (pickled, structural)
                two digests of the IR as its builder left it, before the passes that
                print it: its pickle's (its objects in their own order, a set in its
                iteration order: cheap, and two equal IRs may differ in it), then its
                structure's (each object by its fields, a set's elements sorted by their
                own, a shared object by its first visit: the same for equal IRs). Two
                IRs of one digest print one text: the menu takes a kernel of either
                digest as the kernel the class made from it, and prints the IR where it
                has neither. `structural` is None for an IR holding an object of no
                form (no dataclass, no builtin): printed

`structural` is also the form of a builder's call (`Kernels.built`: the builder and
its arguments, a kernel found by it with no IR built). A function is its module and
name (one of a module's own: a nested function, a closure, has no form), an
expression node (`expr.Expr`) its structure's digest (`Expr.key`: the same in any
graph and after any history), and a record that says what identifies it (its
`__content__`, what `compiler.kernel.cache.key` reads: a factor's traced residual and its
loss's formula, a field's chart operations) its fields and that content, so two
functions or losses of one name and other formulas are two.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import pickle
import types

from dsolve.expr import Expr

_ATOMS = (bool, int, str)


def pickled(ir) -> str:
    return hashlib.sha256(pickle.dumps(ir, 5)).hexdigest()


def structural(ir) -> str | None:
    met, out = {}, []

    def part(x) -> str:
        at = len(out)
        walk(x)
        text = "\x00".join(out[at:])
        del out[at:]
        return text

    def walk(x) -> None:
        t = type(x)
        if x is None or t in _ATOMS:
            out.append(f"{t.__name__}:{x!r}")
        elif t is float:
            out.append(f"f:{x.hex()}")
        elif isinstance(x, enum.Enum):
            out.append(f"e:{t.__qualname__}.{x.name}")
        elif t is Expr:
            out.append(f"x:{x.key[1]}")
        elif t is types.FunctionType and "<" not in x.__qualname__:
            out.append(f"fn:{x.__module__}.{x.__qualname__}")
        elif t in (tuple, list):
            out.append(f"{t.__name__}[{len(x)}")
            for e in x:
                walk(e)
            out.append("]")
        elif t in (set, frozenset):
            out.append(f"set[{len(x)}")
            out.extend(sorted(part(e) for e in x))
            out.append("]")
        elif t is dict:
            out.append(f"dict[{len(x)}")
            for k, v in x.items():
                walk(k)
                walk(v)
            out.append("]")
        elif id(x) in met:
            out.append(f"ref:{met[id(x)]}")
        elif dataclasses.is_dataclass(x):
            met[id(x)] = len(met)
            out.append(f"{t.__module__}.{t.__qualname__}(")
            for f in dataclasses.fields(x):
                out.append(f.name)
                walk(getattr(x, f.name))
            if hasattr(t, "__content__"):
                walk(x.__content__())
            out.append(")")
        else:
            raise TypeError(t.__qualname__)

    try:
        walk(ir)
    except TypeError:
        return None
    return hashlib.sha256("\x00".join(out).encode()).hexdigest()


def forms(ir) -> tuple:
    return pickled(ir), structural(ir)


__all__ = ["forms", "pickled", "structural"]
