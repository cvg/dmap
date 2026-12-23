# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The compile cache: a generated module per key, built once per process, written
content-addressed, and imported unbuilt by a later process.

    key(*parts)                    sha256 (32 hex) of the parts' canonical form:
                                   dataclasses by every field (repr=False ones too),
                                   expression-graph roots by their structure (the factor
                                   math), containers by their items; a value of any
                                   other type is refused (a silent str() could alias).
                                   An object may say what identifies it: its
                                   `__content__()` is encoded in its place; one of
                                   a class with `__identity__ = True` is numbered
                                   where the walk first meets it and is that number
                                   after; a dataclass field with metadata
                                   {"key": False} is skipped
    canon(x)                       the canonical form `key` digests: a record
    key_numbers(*parts)            (`key(*parts)`, the identity numbers its walk gave):
                                   one walk where a caller wants both
    numbered(*parts)               (`key(*parts)`, the objects its walk numbered, by
                                   number): what a class is declared from
    CompileCache(directory, disabled)
        .module(stem, parts, build, backend="triton") -> module
                                   `build(disabled)` returns the module text (kernels
                                   printed through the pass pipeline with `disabled`
                                   toggles) on a miss; the backend by name compiles,
                                   loads and keys it (`Toolchain.cache_parts`)

Every key also covers the pass toggles of the cache and the generator: the source text
of every dsolve package whose values reach generated text (`GENERATOR`: a changed
template, pass, printer or damping constant never imports a module an older one wrote).
The directory holds the modules (`loader.load`) and an index file per key naming the
module it made; the index is written after the module, so a reader sees a complete
module or no record.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np

from dsolve.expr import Expr, digest
from dsolve.ir.shared import Store
from .backend import get_backend

#: the dsolve packages (a module by its file) whose source reaches generated text: the
#: generator (`compiler`, `expr`) and every dsolve package it imports. A value may enter a
#: kernel's text without entering its key: the kernels evaluate `solver.lm`'s damping
#: and constants into the text after their keys are formed.
GENERATOR = (
    "cameras",
    "compiler",
    "errors.py",
    "expr",
    "factors",
    "geometry",
    "ir",
    "problem",
    "solver",
)
_SOURCES: dict = {}


def source_sha(*names: str) -> str:
    """sha256 of the source of `names`, each a dsolve package or module by its path under
    the package ("solver", "runtime/trust_region.py"): every .py file by its relative path,
    read once per process."""
    if names not in _SOURCES:
        root = Path(__file__).resolve().parents[2]
        h = hashlib.sha256()
        for name in names:
            p = root / name
            for f in sorted(p.rglob("*.py")) if p.is_dir() else [p]:
                h.update(
                    str(f.relative_to(root)).encode() + b"\0" + f.read_bytes() + b"\0"
                )
        _SOURCES[names] = h.hexdigest()
    return _SOURCES[names]


def generator_sha() -> str:
    """`source_sha` of `GENERATOR`: in every key."""
    return source_sha(*GENERATOR)


# roots by identity -> (the roots, held: their ids stay theirs; the digest), the newest
# 64
_DIGESTS: dict = {}


def expr_digest(roots) -> str:
    """The structure of the expression graph under `roots` (`dsolve.expr.digest`),
    digested once per root objects (a graph is immutable once built: a memoized plan's
    math is looked up again by the same objects)."""
    ident = tuple(map(id, roots))
    hit = _DIGESTS.get(ident)
    if hit is not None and all(a is b for a, b in zip(hit[0], roots)):
        return hit[1]
    d = digest(roots)
    if len(_DIGESTS) >= 64:
        del _DIGESTS[next(iter(_DIGESTS))]
    _DIGESTS[ident] = (tuple(roots), d)
    return d


def _canon(x, met: dict | None = None, nodes: list | None = None):
    met = {} if met is None else met
    if hasattr(type(x), "__identity__"):
        if id(x) in met:
            return ["ref", met[id(x)]]
        met[id(x)] = len(met)
        if nodes is not None:  # (a walk that keeps what it numbers: `numbered`)
            nodes.append(x)
    if hasattr(type(x), "__content__"):
        name = f"{type(x).__module__}.{type(x).__qualname__}"
        return ["content", name, _canon(x.__content__(), met, nodes)]
    if x is None or isinstance(x, (bool, int, str)):
        return [type(x).__name__, x]
    if isinstance(x, bytes):
        return ["bytes", x.hex()]
    if isinstance(x, np.ndarray):
        return ["array", x.dtype.str, _canon((x.shape, x.tolist()), met, nodes)]
    if isinstance(x, np.generic) and not isinstance(v := x.item(), np.generic):
        return ["np", x.dtype.str, _canon(v, met, nodes)]
    if isinstance(x, float):
        return ["float", x.hex()]
    if isinstance(x, Expr):
        return ["expr", expr_digest([x])]
    if isinstance(x, enum.Enum):
        return ["enum", f"{type(x).__module__}.{type(x).__qualname__}", x.name]
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return [
            "dataclass",
            f"{type(x).__module__}.{type(x).__qualname__}",
            [
                [f.name, _canon(getattr(x, f.name), met, nodes)]
                for f in dataclasses.fields(x)
                if f.metadata.get("key", True)
            ],
        ]
    if isinstance(x, (list, tuple)):
        if x and all(isinstance(e, Expr) for e in x):
            # one walk: shared subgraphs numbered once
            return ["exprs", expr_digest(list(x))]
        return [type(x).__name__, [_canon(e, met, nodes) for e in x]]
    if isinstance(x, (set, frozenset)):
        return ["set", sorted(json.dumps(_canon(e, met, nodes)) for e in x)]
    if isinstance(x, dict):
        return [
            "dict",
            sorted(
                [json.dumps(_canon(k, met, nodes)), _canon(v, met, nodes)]
                for k, v in x.items()
            ),
        ]
    raise TypeError(
        f"compile-cache key: no canonical form for {type(x).__name__} ({x!r}); pass a "
        "dataclass, an expression, a container or a scalar"
    )


def canon(x) -> list:
    """`x` in canonical form (module docstring): what `key` digests."""
    return _canon(x)


def numbers(x) -> dict:
    """Identity numbers assigned by the compiler's canonical encoder."""
    met = {}
    _canon(x, met)
    return met


def _digest(form) -> str:
    return hashlib.sha256(json.dumps(form, separators=(",", ":")).encode()).hexdigest()[
        :32
    ]


def key(*parts) -> str:
    """The digest of `parts` in canonical form (module docstring)."""
    return _digest(canon(list(parts)))


def numbered(*parts) -> tuple:
    """(`key(*parts)`, every object its walk numbered, by its number): one walk."""
    met, nodes = {}, []
    return _digest(_canon(list(parts), met, nodes)), tuple(nodes)


def key_numbers(*parts) -> tuple:
    """(`key(*parts)`, the identity numbers the walk assigned: `numbers` of the parts in
    their order), from one walk."""
    met = {}
    return _digest(_canon(list(parts), met)), met


class CompileCache:
    """Generated modules by key, under `directory` (the caller's: a run's or the user's
    cache directory), every module printed with the pass toggles `disabled`
    (`passes.TOGGLES`). `seconds`: the host time its `module` calls have taken,
    summed."""

    #: the tables prepares of one structure share: one store for the process, as its
    #: keys name nothing of a cache (`runtime.compile_key.clear` empties it)
    shared = Store()

    def __init__(self, directory: str, disabled: frozenset = frozenset()):
        self.directory = str(directory)
        self.disabled = frozenset(disabled)
        self._mem: dict = {}
        self.seconds = 0.0
        # {key: the modules served by it}: a compile's own, its counts' growth
        # (`runtime.prepared`'s compiled identity)
        self.served: dict = {}

    def module(
        self, stem: str, parts, build: Callable[[frozenset], str], backend="triton"
    ):
        """The module `build` makes for `parts` on the codegen backend named `backend`:
        from this process's memo, else from the directory's index (imported unbuilt,
        re-admitted for this device), else built, admitted, written and indexed; timed
        into `seconds`."""
        t = time.perf_counter()
        try:
            return self._module(stem, parts, build, get_backend(backend))
        finally:
            self.seconds += time.perf_counter() - t

    def _module(self, stem: str, parts, build: Callable[[frozenset], str], backend):
        k = key(*backend.cache_parts(generator_sha(), self.disabled, stem, parts))
        self.served[k] = self.served.get(k, 0) + 1
        arch = backend.current_arch()
        context = getattr(backend, "context_key", None)
        memory_key = (k, arch, context()) if context else (k, arch)
        mod = self._mem.get(memory_key)
        if mod is not None:
            return mod
        index = os.path.join(self.directory, "index", k + ".json")
        rec = _read(index)
        if rec is not None and os.path.exists(rec["path"]):
            mod = backend.import_module(rec["path"], arch)
        else:
            mod, path = backend.load(stem, build(self.disabled), self.directory, arch)
            _write(index, {"stem": stem, "path": path})
        self._mem[memory_key] = mod
        return mod


def _read(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def _write(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(record, f)
    os.replace(tmp, path)


__all__ = [
    "GENERATOR",
    "CompileCache",
    "canon",
    "expr_digest",
    "generator_sha",
    "key",
    "key_numbers",
    "source_sha",
]
