# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Compilation: a generated kernel is its emitted text under its compile options.

    KINDS       every kind of kernel the generator emits -> Kind(section, operation,
                warps): the section of the choices whose compile and launch options
                the kind takes (`SECTION_OPTIONS`; None: the common ones alone), the
                operation whose record may set the fusion (None: `launch.fp_fusion`),
                and whether it is a track (one lane a thread: its warps are its
                lanes' alone, 32 a warp, whatever `launch.warps` says), and the
                declaration flag a class builds it under (`declared`: None, any).
                The fold in column tiles has its own register cap ("fold tile"): no
                measured configuration compiles one, so no card row sets it
    FUSED       the operations whose fusion a kind reads: a fusion on another one is
                refused where the record is settled (`policy.Policy`)
    options(kind, choices) -> Options(warps, fp_fusion, extra, took)
                the ONE place a choice becomes a compile or launch option: every
                kernel of a kind takes its section's, whatever specialization emits it.
                `took`: the choice each option was read from
    Menu        a class's kernels (`runtime.compiled_class`), shared by its scenes' `Kernels`,
                each found by its IR's form (`forms`) before any text is printed.
                `strict`: a compiled class's key, its sealed menu refuses the rest
    Kernels(choices, cache, menu=None)
        compile(kind, ir) -> Compiled   the kernel of `ir`'s text under `kind`'s
                options. Its identity is that text and those options: a body that
                differs in anything it captured is another kernel, and no caller
                supplies a key
        texts()     ((kernel name, its function's text), ...) in the order compiled
        lines()     EXPLAIN's kernel lines: each kernel's options, each with the
                    choice it was read from
    Compiled    one loaded kernel: `fn`, `text` (its function's), `handed` (the compile
                and launch options it hands the backend at each launch), `launches`
        bound()     the same executable, its launches and options another's (a
                    class's scene's: `Menu`)

A kind that is not in `KINDS` is refused by name: a new kernel declares which options
reach it.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
from dataclasses import dataclass, field, replace

from ...errors import Refusal, Refused
from dsolve.compiler.kernel import ir as K
from dsolve.compiler.kernel.backend import get_backend, lowering_target
from ..products import made
from . import forms
from .choices import Choices, refuse


@dataclass(frozen=True)
class Kind:
    section: str | None = None
    operation: str | None = None
    track: bool = False
    backend: str | None = None
    declared: str | None = None

    def scope(self):
        """A non-default member's binding scope, including its resident context."""
        if self.backend is None:
            return ()
        backend = get_backend(self.backend)
        context = getattr(backend, "context_key", None)
        return (self.backend, backend.current_arch(), context() if context else None)


@dataclass(frozen=True)
class ModuleSource:
    """A complete backend module with a named entry and its runtime argument types."""

    name: str
    text: str
    param_types: dict[str, str]


#: per section, (the backend's option, the choice that sets it): None leaves the
#: backend's own value
SECTION_OPTIONS = {
    "fold": (("maxnreg", "fold.maxnreg"),),
    "fold tile": (("maxnreg", "fold.tile_maxnreg"),),
    "schur": (
        ("num_warps", "schur.warps"),
        ("num_stages", "schur.stages"),
        ("maxnreg", "schur.maxnreg"),
    ),
}
_FOLD, _SCHUR, _COMMON = Kind("fold", "linearize"), Kind("schur", "schur"), Kind()
_BACKSUB, _MERIT = Kind(operation="backsub"), Kind(operation="merit")
_PIVOT, _PRODUCTS = Kind(operation="pivot"), Kind(operation="schur")
KINDS = {
    "reduced_pair": _COMMON,
    "refresh": Kind(operation="refresh"),
    "gather": _COMMON,
    "linearize": _FOLD,
    "placed observation": Kind("fold", "linearize", backend="gluon"),
    "linearize tile": Kind("fold tile", "linearize"),
    "observation_split": _FOLD,
    "observation_contract": _FOLD,
    "observation_direct": _FOLD,
    "statistics": Kind("fold", "linearize", declared="statistics"),
    "inverse": _PIVOT,
    "cross": _PIVOT,
    "products": _PRODUCTS,
    "contract": _PRODUCTS,
    "class schur": _SCHUR,
    "class merge": _COMMON,
    "clear": _COMMON,
    "backsub": _BACKSUB,
    "owned backsub": _BACKSUB,
    "block_step": _BACKSUB,
    "stage backsub": _COMMON,  # (a row-form stage's, fp64: `local.recover`)
    "retract": Kind(operation="retract"),
    "evaluate": _MERIT,
    "owned merit": _MERIT,
    "sample": _MERIT,
    "damp": _COMMON,
    "damp_matrix": _COMMON,
    "stop": Kind(operation="stop"),
}
FUSED = frozenset(k.operation for k in KINDS.values() if k.operation)


@dataclass(frozen=True)
class Options:
    """`warps`: None, the launch's own rule (a warp per 32 lanes of its block);
    `extra`: ((the backend's option, its value), ...), sorted; `took`: ((the backend's
    option, the choice it was read from), ...), no part of a kernel's identity."""

    warps: int | None
    fp_fusion: bool
    extra: tuple
    took: tuple = field(default=(), compare=False)


def _option_inputs(kind: str, choices: Choices) -> tuple:
    """Only the choices this kind reads. A builder lookup needs these inputs,
    leaving the launch options and their provenance to the kernel's compile."""
    if kind not in KINDS:
        why = f"no kind of generated kernel: one of {sorted(KINDS)}"
        refuse("kernel kind", kind, why, "declare the kind in compiled.KINDS")
    k = KINDS[kind]
    named = () if k.section is None else SECTION_OPTIONS[k.section]
    section = tuple((o, n, v) for o, n in named if (v := choices.get(n)))
    launch = choices.launch
    warps = None
    if not k.track and not any(o == "num_warps" for o, _, _ in section):
        warps = launch.warps
    fusion = None if k.operation is None else choices.operation(k.operation).fusion
    default = launch.fp_fusion if fusion is None else None
    return k, section, warps, fusion, default, launch.target


def options(kind: str, choices: Choices) -> Options:
    k, section, warps, fusion, default, target = _option_inputs(kind, choices)
    extra = {o: v for o, _, v in section}
    took = {o: name for o, name, _ in section}
    if "num_warps" in extra:
        warps = extra.pop("num_warps")
    elif not k.track:
        took["num_warps"] = "launch.warps"
    if fusion is None:
        fusion, took["enable_fp_fusion"] = default, "launch.fp_fusion"
    else:
        took["enable_fp_fusion"] = f"operations[{k.operation}].fusion"
    if target is not None:  # (`Compiled` hands the backend's options)
        extra["target"], took["target"] = target, "launch.target"
    extra = tuple(sorted((o, v) for o, v in extra.items() if v))
    return Options(warps, fusion, extra, tuple(sorted(took.items())))


class Compiled:
    """One loaded kernel (module docstring). Called with its grid and its arguments by
    name, it launches: the arguments its function does not take are left out."""

    def __init__(self, kind: str, ir, printed: str, opts: Options, cache):
        backend = get_backend(KINDS[kind].backend or "triton")
        supplied = isinstance(ir, ModuleSource)
        source = printed if supplied else backend.module({"role": "generated"}, printed)
        # Unmasked gathered tables feed scalar reads in the KIR member loop.
        gathered = (
            set()
            if supplied
            else {
                K.pointer_base(b.addr, ir.types)
                for b in ir.binds.values()
                if b.load_dtype == "f32" and b.mask is None and not b.native
            }
        )
        self._load(
            kind, ir.name, ir.param_types, source, supplied, opts, gathered, cache
        )

    def _load(self, kind, name, types, source, supplied, opts, gathered, cache):
        """Its module loaded through `cache`: `record` holds what loads it again."""
        backend = KINDS[kind].backend or "triton"
        self.backend, self.name, self.options = get_backend(backend), name, opts
        self.kind, self.types = kind, types
        parts = (source, opts) if supplied or KINDS[kind].backend else (source,)
        selection = {"backend": backend} if KINDS[kind].backend else {}
        # (the early setup for this kernel's target: a Gluon member's is the default's,
        # whose hook its launch sets, `lowered`)
        target = dict(opts.extra).get("target") if backend == "triton" else None
        with lowering_target(target):
            module = cache.module(name, parts, lambda _: source, **selection)
        self.fn = getattr(module, name)
        self.scalar_tables = tuple(
            sorted(set(gathered).intersection(self.fn.arg_names))
        )
        self.text = inspect.getsource(self.fn.fn)
        self.lines = len(source.splitlines())
        self.handed, self.launches = None, 0
        self.record = kind, name, types, source, supplied, opts, self.scalar_tables

    @classmethod
    def loaded(cls, record, cache) -> Compiled:
        """The kernel `record` (a `Compiled.record`) names, its module from `cache`."""
        out = cls.__new__(cls)
        out._load(*record, cache)
        return out

    scalars = None
    blocks = ()  # other card-row block widths to register on the first launch

    def bound(self) -> Compiled:
        """This kernel for one scene of a class (`Menu`): its executable shared, its
        launches and its last launch's options the scene's own."""
        out = copy.copy(self)
        out.handed, out.launches = None, 0
        return out

    @functools.cached_property
    def lowered(self) -> dict:
        # the lowering target's compile options by the backend's arch (`lowering`),
        # read at the first launch: CUDA is initialized by then
        target, backend = (
            dict(self.options.extra).get("target"),
            get_backend(KINDS[self.kind].backend or "triton"),
        )
        arch = backend.current_arch()
        if backend.name == "gluon":
            # Stock's process-wide pipeline contributes to the public JIT cache key
            # on some targets. A mixed menu may restore its Gluon member first.
            get_backend("triton").lowering(None, arch)
        return backend.lowering(target, arch)

    def launch_options(self, block, lowered=None):
        opts = self.options
        return dict(
            num_warps=opts.warps or max(1, block // 32),
            enable_fp_fusion=opts.fp_fusion,
            **{o: v for o, v in opts.extra if o != "target"},
            **(self.lowered if lowered is None else lowered),
        )

    def shared(self, arch: str, **constants) -> int:
        """Triton's shared memory of this kernel compiled for `arch` (no device), its
        constexprs at `constants` (a launch's, its warps as `__call__` takes them)."""
        block = constants.get("B") or constants.get("BLOCK") or 128
        low = self.backend.lowering(dict(self.options.extra).get("target"), arch)
        return self.backend.offline_shared(
            self.fn, self.types, arch, constants, self.launch_options(block, low)
        )

    def ready(self, grid, **args):
        """Warm this exact ABI on the current device without launching it."""
        args = {k: v for k, v in args.items() if k in self.fn.arg_names}
        if self.scalars:
            args.update(self.scalars)
        block = args.get("B") or args.get("BLOCK") or 128
        return self.backend.ready(self.fn, grid, **args, **self.launch_options(block))

    def resources(self, grid, **args):
        """The loaded function's resources for this launch specialization."""
        return self.backend.resources(self.ready(grid, **args))

    def __call__(self, grid, **args):
        args = {k: v for k, v in args.items() if k in self.fn.arg_names}
        if self.scalars:
            args.update(self.scalars)
        block = args.get("B") or args.get("BLOCK") or 128
        if self.blocks:
            for other in self.blocks:
                at = args | {"B": other} | self.launch_options(other)
                self.backend.ready(self.fn, grid, **at)
            self.blocks = ()
        self.handed = self.launch_options(block)
        self.launches += 1
        return self.backend.launch(self.fn, grid, **args, **self.handed)


def cast_gathered_loads(ir):
    """Round each gathered input at its load to the recorded storage precision.

    The backing tensor may be wider. Member-major bindings already read their own
    placed representation.
    """
    narrow = {
        k
        for k, t in ir.param_types.items()
        if t == "*f32" and k.startswith("V") and k[1:].isdigit()
    }
    if narrow:
        for name, binding in ir.binds.items():
            if (
                binding.kind == "load"
                and not binding.native
                and K.pointer_base(binding.addr, ir.types) in narrow
            ):
                ir.binds[name] = replace(binding, load_dtype="f32")


class Menu:
    """A class's kernels by identity (`runtime.compiled_class`): open, its first scenes' kernels
    are made into it; `sealed`, a scene's `Kernels` finds each there and makes only
    what it lacks, into its own (a late build, which the class's meter counts), or
    refuses it by name where `strict` (the key of the compiled class it is). A
    scene launches its own handle on each (`Compiled.bound`: one executable, each
    scene's launches and options its own). `forms`: each kernel's identity by the
    forms of the IRs it was printed from (`generator.forms`) and their print (the
    cache's switch, the options), learned while open: a scene's IR of a known form
    takes its kernel unprinted. `trust`: the carrier's kernels
    (`runtime.trust_region.kernels`), the class's handles. For per-landmark acceptance it
    maps each operation precision to its handles (`lane_carrier.lane_kernels`)."""

    def __init__(self, strict=None):
        self.kernels, self.sealed, self.trust, self.forms = _Kept(), False, None, {}
        self.strict = strict

    def find(self, ir, at: tuple, digests=(forms.pickled, forms.structural)) -> tuple:
        """(the identity of the kernel of `ir`'s form printed under `at`, None where
        the menu knows none; the keys a print of `ir` teaches it, `learn`). `ir` may
        be a builder's call (`Kernels.built`), found by its structure alone."""
        keys = []
        for digest in digests:
            key = (digest(ir), at)
            if key[0] is not None and key in self.forms:
                self.learn(keys, self.forms[key])
                return self.forms[key], ()
            keys.append(key)
        return None, keys

    def builder(self, kind, call, disabled, choices):
        """Find a builder call for either a dry launch or an executable one."""
        at = (disabled, _option_inputs(kind, choices), *KINDS[kind].scope())
        return self.find(call, at, (forms.structural,))

    def learn(self, keys, identity) -> None:
        """`keys` (`find`) the forms of `identity`'s kernel, while the menu is open."""
        for key in keys:
            if key[0] is not None and not self.sealed:
                self.forms[key] = identity


class _Kept(dict):
    """A menu's kernels by identity, those of a class store (`runtime.compiled_class`) each
    loaded at its first read: a scene warms the kernels it takes alone."""

    def __init__(self):
        super().__init__()
        self.kept, self.cache = {}, None

    def restore(self, records: dict, cache) -> None:
        self.kept.update(records)
        self.cache = cache

    def records(self) -> dict:
        """Every kernel's `Compiled.record`, loaded or not."""
        return self.kept | {k: v.record for k, v in self.items()}

    def __contains__(self, identity) -> bool:
        return dict.__contains__(self, identity) or identity in self.kept

    def __missing__(self, identity) -> Compiled:
        record = self.kept[identity]
        kernel = made("module", Compiled.loaded, record, self.cache)  # (as built)
        dict.__setitem__(self, identity, kernel)
        del self.kept[identity]  # (once built: a failed load keeps its record)
        return kernel


class _Handles(dict):
    """A scene's kernels over its class's `menu` (`Kernels._by`), by identity: a kernel
    of the menu's is found there and bound to the scene at its first read; one the
    scene makes goes into the menu while it was open at the scene's prepare, and is
    the scene's own (a late build) where it was sealed."""

    def __init__(self, menu: Menu):
        super().__init__()
        self.menu, self.open = menu, not menu.sealed

    def __contains__(self, identity) -> bool:
        return dict.__contains__(self, identity) or identity in self.menu.kernels

    def __missing__(self, identity) -> Compiled:
        out = self.menu.kernels[identity].bound()
        dict.__setitem__(self, identity, out)
        return out

    def __setitem__(self, identity, kernel: Compiled) -> None:
        if self.open:  # (the class's kernel: this scene's handle on it)
            self.menu.kernels[identity], kernel = kernel, kernel.bound()
        dict.__setitem__(self, identity, kernel)


class Kernels:
    """The kernels of one prepared implementation (module docstring), over a class's
    `menu` (`Menu`) where it has one."""

    def __init__(self, choices: Choices, cache, menu: Menu | None = None, scalars=None):
        self.scalars = scalars
        self.choices, self.cache, self.menu = choices, cache, menu
        self._by = {} if menu is None else _Handles(menu)  # (the scene's own handles)
        self.latest = None  # (the identity of the kernel `compile` returned last)

    @property
    def sealed(self) -> bool:
        """Whether its kernels are a sealed class's (`Menu`)."""
        return self.menu is not None and self.menu.sealed

    def compile(self, kind: str, ir, *, ready=()) -> Compiled:
        """Compile a KIR or complete module. Warm all requested (grid, args) pairs
        before publishing a new member in the class menu."""
        opts = options(kind, self.choices)
        declared = KINDS[kind]
        supplied = isinstance(ir, ModuleSource)
        if declared.backend == "gluon" and not supplied:
            placements = {
                b.placement
                for b in K.walk(ir.blocks)
                if isinstance(b, K.Block) and b.placement
            }
            if placements:
                (rows,) = placements
                extra = dict(opts.extra, maxnreg=rows.registers)
                took = dict(opts.took, num_warps="warp rows", maxnreg="warp rows")
                opts = replace(
                    opts,
                    warps=rows.warps,
                    extra=tuple(sorted(extra.items())),
                    took=tuple(sorted(took.items())),
                )
        if not supplied:
            cast_gathered_loads(ir)
            ir.runtime_integers = True
            ir.do_not_specialize_on_alignment = ("Cost",)
        scope = declared.scope()
        at = (self.cache.disabled, opts, *scope)
        identity, keys = (None, ()) if self.menu is None else self.menu.find(ir, at)
        if identity is None:
            if supplied:
                printed = ir.text
                scope = (*scope, tuple(sorted(ir.param_types.items())))
            else:
                printer = get_backend(declared.backend or "triton")
                printed = made("kernel", printer.source, ir, self.cache.disabled)
            identity = (
                ir.name,
                hashlib.sha256(printed.encode()).hexdigest(),
                opts,
                *scope,
            )
        new = identity not in self._by
        if new:
            if self.sealed and self.menu.strict:
                why = f"the sealed class {self.menu.strict} built no such kernel"
                change = "call dsolve.compile(new_problem) for this layout"
                if flag := declared.declared:  # (built where the class declares it)
                    change = f"compile a class declared with {flag}=True (`declare`) on"
                    change += " a scene of this form, prepare it alone, or solve "
                    change += f"without {flag}"
                where, asked = f"class {self.menu.strict}", f"{kind} kernel {ir.name}"
                raise Refused([Refusal("not_built", where, asked, why, change)])
            out = made("module", Compiled, kind, ir, printed, opts, self.cache)
        else:
            out = self._by[identity]
        for grid, args in ready:
            self._bind(out.bound() if self.scalars else out).ready(grid, **args)
        if new:
            self._by[identity] = out
        if keys:
            self.menu.learn(keys, identity)
        self.latest = identity
        return self._bind(self._by[identity])

    def _bind(self, kernel):
        if self.scalars:
            kernel.scalars = {
                k: v for k, v in self.scalars.items() if k in kernel.fn.arg_names
            }
        return kernel

    def built(self, kind: str, call, make) -> Compiled:
        """The kernel `make()` compiles (`compile`), taken from the menu by the form of
        `call` (what `make` reads: its builder, the builder's arguments) where the menu
        knows it, with no IR built. A call of no form is made."""
        if self.menu is None:
            return make()
        known, keys = self.menu.builder(kind, call, self.cache.disabled, self.choices)
        if known is not None:
            return self._bind(self._by[known])
        out = make()
        self.menu.learn(keys, self.latest)
        return out

    def texts(self) -> tuple:
        return tuple((k.name, k.text) for k in self._by.values())

    def lines(self) -> list:
        out = []
        for k in self._by.values():
            o = k.options
            values = {"num_warps": o.warps, "enable_fp_fusion": o.fp_fusion}
            values |= dict(o.extra)
            said = ", ".join(f"{n}={values[n]!r} [{c}]" for n, c in o.took)
            out.append(f"  kernel {k.name} ({k.kind}): {said}")
        return out

    def __iter__(self):
        return iter(self._by.values())

    def __len__(self) -> int:
        return len(self._by)


__all__ = [
    "FUSED",
    "KINDS",
    "SECTION_OPTIONS",
    "Compiled",
    "Kernels",
    "Kind",
    "Menu",
    "ModuleSource",
    "Options",
    "options",
]
