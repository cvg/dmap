# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""What prepares of one structure share, keyed by what makes it.

    Made(fn, *args)   a host value by how it is made, `fn(*args)`, made when read first
                      (`value`), its arrays read-only. An argument is an array (copied
                      here, keyed by its dtype, shape and bytes), a bool, an int, a
                      float, a str or None, a tuple of those, or a `Made` (by its key:
                      a large array one made is never digested). Any other is refused
                      by its type, before anything is read. `key`: `fn`, their keys
    producer(fn)      `fn` checked once: a module function of dsolve (no closure, default,
                      method, partial or lambda) whose code loads no global but numpy's
                      or torch's module, a builtin of `BUILTINS`, another producer or
                      a class whose constructor reads its arguments alone (its `pure`:
                      a table's form, `segments.Segments`, a value as an array is)
    Store()           a store of what was made under a key (a table's values on the
                      host, read-only), one plan's at most (`put`, `keep`), within a
                      caller's cap of bytes or whole

A producer's code reaches its arguments and nothing else, so a key describes all it
reads: no object of a problem, a plan or a registry is an argument's form, no module's
state is in its reach. Whatever reads those (a type's operations, a trace, a record, a
constant) runs at every prepare and hands it arrays and numbers. A `Made` is not its
value: `np.asarray(made)` reads it (`np.array(made)`: a copy of the caller's own), as
do a tuple's items and `bool`, made then.
"""

from __future__ import annotations

import dis
import struct
from hashlib import blake2b
from types import CodeType, FunctionType, ModuleType

import numpy as np

#: the modules and the builtins a producer's code may name
PURE = ("numpy", "torch")
BUILTINS = frozenset("len range zip tuple int bool float min max sum abs any".split())
_SCALARS = (bool, int, float, str, type(None))


class _Unmade:
    """No value yet (`Made`): one object, which a copy and a pickle keep."""

    def __reduce__(self):
        return "_UNMADE"


_UNMADE, _CHECKED = _Unmade(), set()  # (no value yet; the producers checked)


def producer(fn, met=None):
    """`fn`, refused unless a producer (module docstring). `met`: those in check."""
    own = isinstance(fn, FunctionType) and fn.__module__.startswith("dsolve.")
    if own and (fn in _CHECKED or fn in (met or ())):
        return fn
    bare = own and fn.__qualname__ == fn.__name__ != "<lambda>"
    if not bare or fn.__closure__ or fn.__defaults__ or fn.__kwdefaults__:
        what = fn.__qualname__ if isinstance(fn, FunctionType) else type(fn).__name__
        raise TypeError(f"a producer is a module function of its arguments: {what}")
    top, met = met is None, {fn} if met is None else met | {fn}
    codes = [fn.__code__]
    for code in codes:
        codes += [c for c in code.co_consts if isinstance(c, CodeType)]
        for op in dis.get_instructions(code):
            if not op.opname.endswith(("_GLOBAL", "_GLOBALS", "_NAME")):
                continue
            x = fn.__globals__.get(op.argval, op.argval in BUILTINS and BUILTINS)
            pure = isinstance(x, ModuleType) and x.__name__.split(".")[0] in PURE
            pure = pure or x is BUILTINS or isinstance(x, FunctionType)
            pure = pure or isinstance(x, type) and getattr(x, "pure", False) is True
            if op.opname != "LOAD_GLOBAL" or not pure:
                what = f"{fn.__qualname__} has {op.opname} {op.argval!r}"
                raise TypeError(f"a producer reads its arguments alone: {what}")
            if isinstance(x, FunctionType):
                producer(x, met)
    if top:  # (every callee passed: none is recorded of a refused one)
        _CHECKED.add(fn)
    return fn


def _plain(x):
    """(`x` as a producer receives it, its key), refused by its type alone."""
    if type(x) is Made:
        return x, x.key
    if type(x) is np.ndarray and x.dtype.kind in "biuf":  # (its `str` names it whole)
        a = np.array(x, order="C")
        a.setflags(write=False)
        return a, ("array", a.dtype.str, a.shape, blake2b(a.data).digest())
    if type(x) in _SCALARS:
        return x, (type(x).__name__, struct.pack("<d", x) if type(x) is float else x)
    if type(x) is tuple:
        items = [_plain(e) for e in x]
        return tuple(a for a, _ in items), ("tuple", *(k for _, k in items))
    raise TypeError(
        f"a shared value's argument is an array, a number, a text, None, a tuple of "
        f"those or a Made, not a {type(x).__qualname__}: reduce it before"
    )


def _frozen(x):
    """A producer's value (an array, a form, a tuple of values, None), its arrays
    read-only (a form is, as made)."""
    for e in x if type(x) is tuple else ():
        _frozen(e)
    if isinstance(x, np.ndarray):
        x.setflags(write=False)
    return x


class Made:
    """A host value by how it is made (module docstring)."""

    def __init__(self, fn, *args):
        plain = [_plain(a) for a in args]
        self.fn, self.args = producer(fn), tuple(a for a, _ in plain)
        self.key, self._value = (fn, *(k for _, k in plain)), _UNMADE

    @property
    def value(self):
        if self._value is _UNMADE:
            args = (a.value if type(a) is Made else a for a in self.args)
            self._value = _frozen(self.fn(*args))
        return self._value

    def __array__(self, dtype=None, copy=None):
        return np.array(self.value, dtype=dtype, copy=copy)

    def __bool__(self):
        return bool(self.value)

    def __getitem__(self, at):
        return self.value[at]


class Store:
    """What was made under a key (module docstring). An array it keeps is its own: made
    for it by the one door that puts it and held by nothing else, a reader copies out
    of it. Single-threaded, as a compile cache's other state: a concurrent `put` fails
    loudly. `verify`: a test's switch, a reader then makes each value found again and
    compares."""

    verify = False

    def __init__(self):
        self._held = {}

    def get(self, key):
        return self._held[key][0] if key in self._held else None

    def put(self, key, value, nbytes: int, used=(), cap=None) -> bool:
        """Whether `value` (`nbytes` of the host's memory) is kept: when it fits `cap`
        bytes beside the values of the keys `used` (the open plan's; None: whatever
        its size), what is not of them then dropped. One refused drops nothing."""
        taken = sum(n for k, (_, n) in self._held.items() if k in used)
        if cap is not None and taken + nbytes > cap:
            return False
        self.keep(used)
        self._held[key] = (value, nbytes)
        return True

    def keep(self, used, cap=None) -> list:
        """Keep the keys `used` alone (a plan's, as it allocates: one plan's tables are
        the most it keeps), in their order those that fit `cap` bytes (None: all):
        -> [(key, bytes)] of those the cap left out."""
        held, self._held, over = self._held, {}, []
        for k in (k for k in used if k in held):
            if cap is not None and self.nbytes() + held[k][1] > cap:
                over.append((k, held[k][1]))
            else:
                self._held[k] = held[k]
        return over

    def nbytes(self) -> int:
        return sum(n for _, n in self._held.values())
