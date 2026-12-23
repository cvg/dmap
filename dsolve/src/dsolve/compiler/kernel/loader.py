# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The generated-module loader for Triton and Gluon: write admitted modules into a
directory its caller owns (the compile cache's), pass it through the verifier's
admission checks, and import it with its JIT functions keyed by its text (`_keys`:
Triton's function hash, a Triton internal). The passes verify KIR before printing.
The arch it admits for is the toolchain's (`Toolchain.current_arch`), and on it each
import sets the lowering's stage hook where the module's target lowers, before the
module's kernels exist (`backend.prepare_lowering`, `backend.lowering_target`).

    load(stem, source, directory, arch)   -> (module, path)   admit, write, import
    import_module(path, arch)             -> module           admit the written text,
                                                              import, key by text
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import tempfile
from dataclasses import dataclass
from typing import Optional

from . import verify
from .internals import prepare_shared_on_load, set_function_hash


@dataclass(frozen=True)
class Dialect:
    jit: str
    language: str
    imports: frozenset[str]


TRITON = Dialect(
    "triton.jit",
    "tl",
    frozenset(
        {
            "import triton",
            "import triton.language as tl",
            "from triton.language.extra.cuda import libdevice",
            "from __future__ import annotations",
        }
    ),
)
GLUON = Dialect(
    "gluon.jit",
    "gl",
    frozenset(
        {
            "import triton",
            "from triton.experimental import gluon",
            "from triton.experimental.gluon import language as gl",
            "from triton.experimental.gluon import language as tl",
            "from triton.experimental.gluon.language.extra import libdevice",
            "from triton.experimental.gluon.language.nvidia.ampere import mma_v2",
        }
    ),
)


def load(stem: str, source: str, directory: str, arch: Optional[str], dialect=TRITON):
    """Admit, write (content-addressed: `<stem>_<sha1 of the text>.py` in `directory`)
    and import a generated module. `arch`: `sm_<major><minor>` the module is compiled
    for (`Toolchain.current_arch()`), None when unknown."""
    functions, pooled = _admit(source, stem, arch, dialect)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(
        directory, f"{stem}_{hashlib.sha1(source.encode()).hexdigest()[:12]}.py"
    )
    if not os.path.exists(path):
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".py.tmp")
        with os.fdopen(fd, "w") as f:
            f.write(source)
        # atomic: a concurrent process reads all of the module or none
        os.replace(tmp, path)
    return _import(path, source, functions, pooled, dialect, arch), path


def import_module(path: str, arch: Optional[str], dialect=TRITON):
    """Import a module `load` wrote (in this process or an earlier one), re-admitted for
    this process's arch."""
    with open(path) as f:
        source = f.read()
    functions, pooled = _admit(source, os.path.basename(path), arch, dialect)
    return _import(path, source, functions, pooled, dialect, arch)


def _admit(source: str, where: str, arch: Optional[str], dialect=TRITON) -> tuple:
    """The verifier's admission and the module-structure check of `source`, on one parse
    of it; the names of its JIT functions (`_keys`) and its pooled entries
    (`_pool_entries`), both of the functions the structure check admitted."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        tree = None  # (the admission names it: module_syntax)
    errs = verify.admission(source, where=where, arch=arch, tree=tree)
    if errs:
        raise RuntimeError(
            f"generated module {where} rejected by the verifier:\n"
            + "\n".join(map(str, errs))
        )
    admitted = _module_structure(source, where, tree, dialect)
    return [fn.name for fn in admitted], _pool_entries(source, admitted)


def _import(
    path: str, source: str, functions: list, pooled: str, dialect, arch: Optional[str]
):
    from .backend import _TARGET, prepare_lowering

    # (before any kernel of the module is built: its key)
    prepare_lowering(arch, _TARGET.get())
    name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(f"dsolve_generated_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(source, path, "exec", dont_inherit=True), mod.__dict__)
    if dialect is GLUON or pooled:
        for name in functions:
            prepare_shared_on_load(getattr(mod, name), pooled=pooled)
    _keys(mod, source, functions)
    return mod


def _pool_entries(source: str, admitted: list) -> str:
    """The pooled entries of an admitted module, by name ("" where it declares no
    dynamic shared pool): of its admitted functions (`ast.FunctionDef`s,
    `_module_structure`), those whose own text holds the pool's mark (`shared.MARK`).
    Not the module's first function: the printer puts the helpers first. A mark outside
    every function names them all, as the module-wide pool flag reads it."""
    from .shared import MARK

    if MARK not in source:
        return ""
    lines = source.splitlines()
    owners = [
        f.name
        for f in admitted
        if MARK in "\n".join(lines[f.lineno - 1 : f.end_lineno])
    ]
    return ", ".join(owners or [f.name for f in admitted])


# Generated modules have no host code. Keep the imports explicit: their versions are
# part of the compile key.
_BUILTINS = {
    "abs",
    "bool",
    "enumerate",
    "float",
    "int",
    "len",
    "list",
    "max",
    "min",
    "range",
    "sum",
    "tuple",
    "zip",
}


def _literal(node) -> bool:
    """Immutable Python literals only (including negative numbers and tuples of
    literals)."""
    if isinstance(node, ast.Tuple):
        return all(_literal(x) for x in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return isinstance(node.operand, ast.Constant) and type(node.operand.value) in (
            int,
            float,
            complex,
        )
    return isinstance(node, ast.Constant) and type(node.value) in (
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        bytes,
    )


def _jit(node, jit) -> bool:
    """`@triton.jit`, or the printer's `@triton.jit(do_not_specialize=[...])` naming
    arguments by string literals."""
    if ast.unparse(node) == jit:
        return True
    named = ("do_not_specialize", "do_not_specialize_on_alignment")
    return (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == jit
        and not node.args
        and 1 <= len(node.keywords) <= 2
        and len({k.arg for k in node.keywords}) == len(node.keywords)
        and all(
            k.arg in named
            and isinstance(k.value, (ast.List, ast.Tuple))
            and len(k.value.elts) > 0
            and all(
                isinstance(e, ast.Constant) and type(e.value) is str
                for e in k.value.elts
            )
            for k in node.keywords
        )
    )


def _module_structure(source: str, where: str, tree=None, dialect=TRITON) -> list:
    """Reject process state and mutable globals before executing any generated source
    (`tree`: its parse, when the caller has one); its functions (`ast.FunctionDef`),
    every one a JIT function."""

    def refuse(node, reason):
        raise RuntimeError(
            f"generated module {where}:{node.lineno} rejected by module_structure: "
            f"{reason}; "
            f"emit imports, immutable literals and @{dialect.jit} functions only; "
            f"pass mode switches as {dialect.language}.constexpr launch arguments"
        )

    tree = ast.parse(source) if tree is None else tree
    names, functions = set(), []
    for stmt in tree.body:
        bound = []
        if (
            isinstance(stmt, (ast.Import, ast.ImportFrom))
            and ast.unparse(stmt) in dialect.imports
        ):
            bound = [a.asname or a.name for a in stmt.names if a.name != "annotations"]
        elif isinstance(stmt, ast.FunctionDef):
            if len(stmt.decorator_list) != 1 or not _jit(
                stmt.decorator_list[0], dialect.jit
            ):
                refuse(
                    stmt,
                    f"every function must have exactly the @{dialect.jit} decorator",
                )
            functions.append(stmt)
            bound = [stmt.name]
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            if not all(isinstance(t, ast.Name) for t in targets) or not _literal(
                stmt.value
            ):
                refuse(stmt, "module constants must be immutable literals")
            if (
                isinstance(stmt, ast.AnnAssign)
                and ast.unparse(stmt.annotation) != f"{dialect.language}.constexpr"
            ):
                refuse(
                    stmt,
                    f"module constant annotations must be {dialect.language}.constexpr",
                )
            bound = [t.id for t in targets]
        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue  # docstrings do not read process state
        else:
            refuse(stmt, "unsupported module statement")
        for name in bound:
            if name in names or name.startswith("__"):
                refuse(stmt, f"module name {name!r} is rebound or reserved")
            names.add(name)

    for fn in functions:
        args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
        args += [a for a in (fn.args.vararg, fn.args.kwarg) if a is not None]
        for default in fn.args.defaults + [
            d for d in fn.args.kw_defaults if d is not None
        ]:
            if not _literal(default):
                refuse(default, "function defaults must be literals")
        for annotation in [a.annotation for a in args] + [fn.returns]:
            if annotation is not None and not (
                isinstance(annotation, ast.Attribute)
                and isinstance(annotation.value, ast.Name)
                and (
                    annotation.value.id == dialect.language
                    or dialect is GLUON
                    and annotation.value.id == "tl"
                    and "tl" in names
                )
                and not annotation.attr.startswith("_")
            ):
                refuse(
                    annotation, "function annotations must name a Triton language type"
                )
        body = [n for stmt in fn.body for n in ast.walk(stmt)]
        local = {a.arg for a in args} | {
            n.id
            for n in body
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        known = names | local | _BUILTINS
        for node in body:
            if isinstance(
                node,
                (
                    ast.Global,
                    ast.Nonlocal,
                    ast.Import,
                    ast.ImportFrom,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Lambda,
                ),
            ):
                refuse(
                    node,
                    "host definitions, imports and global/nonlocal statements are "
                    "forbidden in kernels",
                )
            if isinstance(node, ast.Name) and node.id == "gluon" and dialect is GLUON:
                refuse(node, "gluon is only used for its JIT decorator")
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, (ast.Store, ast.Del)) and node.id in names:
                    refuse(
                        node, f"assignment to module name {node.id!r} inside a function"
                    )
                if isinstance(node.ctx, ast.Load) and node.id not in known:
                    refuse(node, f"undeclared or process-dependent name {node.id!r}")
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "triton"
                and node.attr not in {"language", "cdiv", "next_power_of_2"}
            ):
                refuse(
                    node,
                    "kernels may use Triton language primitives, not host runtime "
                    "state",
                )
            if isinstance(node, ast.Attribute) and (
                node.attr.startswith("_")
                or node.attr
                in {"environ", "getenv", "os", "time", "random", "setattr", "delattr"}
                or isinstance(node.ctx, (ast.Store, ast.Del))
            ):
                refuse(node, "process-state access or attribute mutation")
            if isinstance(node, ast.Subscript) and isinstance(
                node.ctx, (ast.Store, ast.Del)
            ):
                base = node.value
                while isinstance(base, (ast.Attribute, ast.Subscript)):
                    base = base.value
                if isinstance(base, ast.Name) and base.id in names:
                    refuse(node, f"mutation of module name {base.id!r}")
    return functions


def _keys(mod, source: str, functions: list) -> int:
    """Set Triton's function hash (`JITFunction.hash`: what its `cache_key` returns once
    set, the key of its compiled binaries) of the JIT functions `functions` of the
    admitted module `mod` from the module's text, so the first launch skips Triton's own
    hash -- a walk over the function's AST and its callees' (Triton 3.8: ~2-3 us a node,
    2-6 ms a large kernel, 40-100 ms the ~25 kernels a first dense solve loads).
    `functions` is what the module's structure check returned (`_admit`): the check
    proves the text covers every global value and callee. Every other module, and every
    module on a Triton outside `internals.TESTED_TRITON`, keeps Triton's own hashing.
    Returns how many hashes were set."""
    text = hashlib.sha256(source.encode()).hexdigest()
    return sum(set_function_hash(getattr(mod, f), text) for f in functions)


__all__ = ["load", "import_module"]
