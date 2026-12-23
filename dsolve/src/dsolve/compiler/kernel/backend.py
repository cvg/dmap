# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The generated-kernel codegen backends: a registry by name, Triton the default.

A backend is a `Toolchain` (cache key, admission and compile in `load`, arch, launch,
the capture layer's kernel types and launch record) and, when it prints the kernel IR,
a `Printer`. Templates call `get_backend()`, the default, and keep their block-SIMD
vocabulary; a kernel printed for another backend names it
(`CompileCache.module(..., backend=)`, `get_backend(name)`). No backend promises that
it implements every IR operation. Selection is explicit, never process environment
state: `BACKENDS` is the table of names and factories, each called once (on the first
`get_backend(name)`), `register_backend` adds a row, `use_backend` installs an instance
for a scope. A qualified geometry (`launch.FixedLaunch`) runs on any backend:
`qualified_options` and `fixed_options` take the backend's name and ask its
`Toolchain.geometry`, so no caller passes a backend's own launch keyword. `cuda_arch`
is the one owner of the
`sm_<major><minor>` string. The handwritten runtime/extern kernels are outside this
generated-code seam.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Protocol

from dsolve.errors import Refused, refuse_setting
from .launch import FixedLaunch

#: the targets a kernel may be lowered for beside its device's own
#: (`TritonBackend.lowering`): sm_89, whose LLVM forms no `<2 x float>` arithmetic
LOWERING_TARGETS = ("sm_89",)


class Toolchain(Protocol):
    """Compiles and runs one backend's module text.

    `cache_parts` is the compile-cache key's parts: a second toolchain salts them with
    its name, versions and compile options. `load` and `import_module` own admission and
    compilation, including re-admitting cached text for the target architecture
    (`current_arch()`: the arch a module is loaded for, None when unknown;
    `arch(device)`: a device's). A loaded module exposes kernel handles at the
    template's ENTRY names; each handle exposes `.arg_names` in signature order. Only
    `launch` needs to understand how that handle executes, on torch's current stream;
    `ready` makes the binary a launch at those arguments runs, launching nothing.
    JIT toolchains return that binary for `resources(binary)`, and compile the launch
    signatures an admission registers side by side ahead of it
    (`compile_ahead(kernel, signatures, **options)`). A toolchain whose
    module holds context-local handles supplies `context_key()` for resident lookups.
    `geometry(launch)` is the launch keywords of a qualified geometry descriptor
    (`launch.FixedLaunch`), refused when it cannot run it.
    `kernel_types()` are the handles' types (leaves of the capture inventory).
    """

    name: str

    def cache_parts(self, generator: str, disabled: frozenset, stem: str, parts): ...
    def load(self, stem: str, source: str, directory: str, arch: str | None): ...
    def import_module(self, path: str, arch: str | None): ...
    def current_arch(self) -> str | None: ...
    def arch(self, device) -> str: ...
    def launch(self, kernel, grid, *args, **kwargs): ...
    def ready(self, kernel, grid, *args, **kwargs): ...
    def register_signature(self, kernel, args, **options): ...
    def geometry(self, launch) -> dict: ...
    def kernel_types(self) -> tuple: ...


class Printer(Protocol):
    """`source` runs the passes and prints one IR kernel; `module` assembles those
    texts."""

    def source(
        self, ir, disabled: frozenset = frozenset(), *, scalar_gram_columns=False
    ) -> str: ...
    def parameter_names(self, ir, disabled: frozenset) -> frozenset[str]: ...
    def module(self, header: dict, *texts: str) -> str: ...


class Backend(Toolchain, Printer, Protocol):
    """The default backend: a toolchain and a printer. Launch arguments include
    specialization constants. Keyword names and omitted defaults belong to the backend.
    `operand(value)`: the tensor its own kind of launch argument views at the tensor's
    element width (`triton.reinterpret`), else None. `lowering(target, arch)`: the
    compile options of a launch's lowering target (which `target` checks on a
    device)."""

    def target(self, target: str | None, arch: str | None) -> str | None: ...
    def lowering(self, target: str | None, arch: str | None) -> dict: ...
    def operand(self, value): ...


@dataclass(frozen=True)
class Resources:
    registers: int
    spills: int
    static_shared: int
    dynamic_shared: int
    max_dynamic_shared: int
    ctas_per_sm: int = 0


class JITToolchain:
    """Triton and Gluon use the same public JIT launch and warmup on live arguments."""

    def parameter_names(self, ir, disabled: frozenset) -> frozenset[str]:
        """Consume a fresh IR and return its parameter names after lowering."""
        from . import passes

        return frozenset(name for name, _, _ in passes.run(ir, disabled).params)

    @staticmethod
    def launch(kernel, grid, *args, **kwargs):
        # Triton's bracket proxy calls this same entry point. Avoid allocating the
        # proxy on every launch, preserving JITFunction.run's capture hooks.
        return kernel.run(*args, grid=grid, warmup=False, **kwargs)

    @staticmethod
    def ready(kernel, grid, *args, **kwargs):
        # `launch`'s binary built or read, its module loaded (`.run`); nothing launched
        binary = kernel.run(*args, grid=grid, warmup=True, **kwargs)
        binary.run  # noqa: B018 (load the function and apply the JIT's opt-in)
        return binary

    def register_signature(self, kernel, args, **options):
        """Compile the launch signature. Torch dtypes stand for aligned pointers."""
        from triton.runtime.jit import MockTensor

        return self.ready(
            kernel, (1,), *(MockTensor.wrap_dtype(x) for x in args), **options
        )

    @staticmethod
    def compile_ahead(kernel, signatures, **options) -> int:
        """The binaries `register_signature` reads for each launch signature of
        `signatures`, compiled side by side ahead of it (an admission's candidates,
        `internals.compile_side_by_side`); how many compiled."""
        from triton.runtime.jit import MockTensor

        from .internals import compile_side_by_side

        wrap = MockTensor.wrap_dtype
        calls = [(kernel, [wrap(x) for x in args], options) for args in signatures]
        return compile_side_by_side(calls)

    @staticmethod
    def compile_entry(kernel, args, options) -> None:
        """A launch signature's compile and nothing else: the JIT's own entry in warmup
        mode, which compiles a miss and launches nothing (the call
        `internals.compile_side_by_side` captures; a kernel entry stays in this
        module)."""
        kernel.run(*args, grid=(1,), warmup=True, **options)

    def current_arch(self) -> str | None:
        return cuda_arch()

    def arch(self, device) -> str:
        return cuda_arch(device)

    @staticmethod
    def resources(binary) -> Resources:
        from .internals import function_occupancy, function_shared

        static, maximum = function_shared(binary.function)
        return Resources(
            binary.n_regs,
            binary.n_spills,
            static,
            binary.metadata.shared,
            maximum,
            function_occupancy(
                binary.function, binary.metadata.num_warps, binary.metadata.shared
            ),
        )

    @staticmethod
    def kernel_types() -> tuple:
        import triton

        return (triton.KernelInterface,)


class TritonBackend(JITToolchain):
    """Triton codegen backend; the loader owns admission on build and disk hits."""

    name = "triton"

    def source(
        self, ir, disabled: frozenset = frozenset(), *, scalar_gram_columns=False
    ) -> str:
        from . import printer

        return printer.source(
            ir,
            disabled,
            opaque_columns=scalar_gram_columns and self.opaque_gram_columns(),
        )

    def opaque_gram_columns(self) -> bool:
        """The affected code generator: Triton 3.9.x on capability 100 and up."""
        return self.v2f32_codegen(self.current_arch(), ("3.9",))

    def v2f32_codegen(self, arch: str | None, releases=("3.7", "3.8", "3.9")) -> bool:
        """A code generator of `releases` (Triton X.Y) for `arch`, capability 100 and
        up, whose LLVM forms `<2 x float>` arithmetic."""
        from .internals import triton

        return (
            ".".join(triton.__version__.split(".")[:2]) in releases
            and arch is not None
            and int(arch.removeprefix("sm_")) >= 100
        )

    def module(self, header: dict, *texts: str) -> str:
        from . import printer

        return printer.module(header, *texts)

    def load(self, stem: str, source: str, directory: str, arch: str | None):
        from . import loader

        return loader.load(stem, source, directory, arch)

    def import_module(self, path: str, arch: str | None):
        from . import loader

        return loader.import_module(path, arch)

    def cache_parts(self, generator: str, disabled: frozenset, stem: str, parts):
        key = generator, sorted(disabled), stem, parts
        # Source differs on this compiler target, including in a shared disk cache.
        return (*key, "opaque_gram_columns") if self.opaque_gram_columns() else key

    @staticmethod
    def offline_shared(kernel, types, arch, constants, options):
        import triton.backends.compiler

        sig = {
            n: "constexpr" if n in constants else types[n].replace("f", "fp")
            for n in kernel.arg_names
        }
        d16 = [("tt.divisibility", 16)]
        ptrs = {(i,): d16 for i, t in enumerate(sig.values()) if "*" in t}
        from .internals import pool_compilation
        from .shared import MARK, shared_bytes

        source = triton.compiler.ASTSource
        if kernel.is_gluon():
            from triton.experimental.gluon._runtime import GluonASTSource

            source = GluonASTSource
        src = source(kernel, sig, constants, ptrs)
        target = triton.backends.compiler.GPUTarget("cuda", int(arch[3:]), 32)
        with pool_compilation(hasattr(kernel, "_dmap_pooled") or MARK in kernel.src):
            return shared_bytes(triton.compile(src, target, options))

    def target(self, target: str | None, arch: str | None) -> str | None:
        """A launch's lowering `target` on a device of `arch`, installing nothing:
        itself (None: the default, `lowering`'s), refused where neither the device's own
        nor one of `LOWERING_TARGETS` below it."""
        if target is None:
            return None
        cap = int(target[3:]) if target in LOWERING_TARGETS else 0
        if target != arch and not (cap and arch and cap <= int(arch[3:])):
            raise refuse_setting(
                "the lowering target",
                repr(target),
                f"the device's own ({arch}) or one of {LOWERING_TARGETS} below it",
                "set one of those, or leave the target unset",
            )
        return target

    def lowering(self, target: str | None, arch: str | None) -> dict:
        """Triton's options lowering a kernel for `target` (None: sm_89 where the code
        generator forms `<2 x float>`, `v2f32_codegen`, else the device's own) on a
        device of `arch`: none for the device's own (today's compile, byte for byte);
        for one below it, Triton's `arch` (its TTIR to LLIR stages) and the PTX stage
        for it (`internals.lower_ptx_at_options_arch`), the binary the device's."""
        if (target := self.target(target, arch)) is None and self.v2f32_codegen(arch):
            target = "sm_89"
        if target in (None, arch):
            return {}
        from .internals import lower_ptx_at_options_arch

        lower_ptx_at_options_arch()
        return {"arch": f"sm{target[3:]}"}

    def geometry(self, launch) -> dict:
        # a qualified descriptor's options are Triton's own keywords, those it declares
        options = dict(launch.options)
        if bad := [k for k in options if k not in launch.takes]:
            raise refuse_setting(
                type(launch).__name__,
                ", ".join(bad),
                f"its launch takes {launch.takes}",
                "declare the options the geometry takes",
            )
        return options

    @staticmethod
    def operand(value):
        import torch
        import triton

        if type(value) is triton.TensorWrapper and torch.is_tensor(t := value.base):
            return t if value.dtype.primitive_bitwidth == 8 * t.element_size() else None
        return None


class GluonBackend(JITToolchain):
    """Typed KIR or a supplied Gluon module, launched by the public JIT."""

    name = "gluon"

    def source(self, ir, disabled=frozenset(), *, scalar_gram_columns=False):
        from . import printer

        return printer.gluon_source(ir, disabled)

    def module(self, header, *texts):
        from . import printer

        return printer.gluon_module(header, *texts)

    def cache_parts(self, generator, disabled, stem, parts):
        from .internals import triton

        return (
            self.name,
            triton.__version__,
            self.current_arch(),
            generator,
            sorted(disabled),
            stem,
            parts,
        )

    def context_key(self):
        from .internals import current_cuda_context

        return current_cuda_context()

    def lowering(self, target, arch):
        if target not in (None, arch):
            raise refuse_setting(
                "Gluon lowering",
                str(target),
                f"the public JIT targets {arch}",
                "use the device target",
            )
        return {}

    @staticmethod
    def _module(read, where, arch, *args):
        from . import loader

        if arch and int(arch.removeprefix("sm_")) < 80:
            raise refuse_setting(
                "Gluon member",
                where,
                f"unsupported target {arch}",
                "use sm_80 or newer, or the stock member",
            )
        try:
            return read(*args, arch, loader.GLUON)
        except (ImportError, OSError) as exc:
            raise refuse_setting(
                "Gluon member",
                where,
                str(exc),
                "install compatible Triton or use the stock member",
            ) from exc

    def load(self, stem, source, directory, arch):
        from . import loader

        return self._module(loader.load, stem, arch, stem, source, directory)

    def import_module(self, path, arch):
        from . import loader

        return self._module(loader.import_module, path, arch, path)

    def launch(self, kernel, grid, *args, **kwargs):
        from .internals import gluon_specialization

        with gluon_specialization(kernel.__name__):
            return super().launch(kernel, grid, *args, **kwargs)

    def ready(self, kernel, grid, *args, **kwargs):
        from .internals import gluon_specialization

        with gluon_specialization(kernel.__name__):
            return super().ready(kernel, grid, *args, **kwargs)

    @staticmethod
    def offline_shared(kernel, types, arch, constants, options):
        return TritonBackend.offline_shared(kernel, types, arch, constants, options)

    def geometry(self, launch):
        return TritonBackend().geometry(launch)


#: the codegen backends by name: a factory each, called on the first `get_backend(name)`
BACKENDS = {"triton": TritonBackend, "gluon": GluonBackend}
_BACKEND: Backend = TritonBackend()
#: the backend instances made or installed, by name
_INSTALLED: dict = {"triton": _BACKEND}
# Identity, not equality/hash: test backends may be unhashable or compare equal.
# The active cache is selected once on installation, never searched per launch.
_OPTIONS: dict = {}
_OPTION_CACHES = [(_BACKEND, _OPTIONS)]


def _options_for(backend):
    for owner, options in _OPTION_CACHES:
        if owner is backend:
            return options
    options = {}
    _OPTION_CACHES.append((backend, options))
    # Bound retention of test backends; active/nested scopes retain their own cache.
    if len(_OPTION_CACHES) > 16:
        del _OPTION_CACHES[0]
    return options


def qualified_options(launch, backend: str = "triton"):
    """The launch keywords of the qualified geometry `launch` on the backend `backend`
    (`Toolchain.geometry`), read-only, cached per descriptor and backend identity.

    A backend's option policy must stay fixed during its installed lifetime.
    """
    b = get_backend(backend)
    options = _OPTIONS if b is _BACKEND else _options_for(b)
    try:
        return options[launch]
    except KeyError:
        result = options[launch] = MappingProxyType(dict(b.geometry(launch)))
        return result


def get_backend(name: str = "triton") -> Backend:
    """The backend `name` (made on first use by its `BACKENDS` factory, which may refuse
    a missing dependency by name); a name outside `BACKENDS` is refused."""
    if name == "triton":
        return _BACKEND
    backend = _INSTALLED.get(name)
    if backend is None:
        if name not in BACKENDS:
            raise refuse_setting(
                "codegen backend",
                repr(name),
                f"registered: {', '.join(map(repr, BACKENDS))}",
                "register_backend(name, factory), or use get_backend('triton')",
            )
        backend = _INSTALLED[name] = BACKENDS[name]()
    return backend


def register_backend(name: str, factory) -> None:
    """A row of `BACKENDS`: `factory()` makes the backend `name` on its first use. A
    taken name is refused: a process never replaces a backend."""
    if name in BACKENDS:
        raise refuse_setting(
            "codegen backend", repr(name), "the name is taken", "register a new name"
        )
    BACKENDS[name] = factory


def operand(value):
    """The tensor a launch argument `value` reads: `value`, a torch tensor, or the one
    the default backend's own argument views (`Backend.operand`); None for any other."""
    import torch

    return value if torch.is_tensor(value) else _BACKEND.operand(value)


def kernel_types() -> tuple:
    """Every installed backend's kernel handle types (`Toolchain.kernel_types`)."""
    return tuple(t for b in _INSTALLED.values() for t in b.kernel_types())


#: the shared memory a block may take (CUDA's opt-in), of a target without its device
SHARED_BYTES = {"sm_80": 166912, "sm_86": 101376, "sm_89": 101376, "sm_90": 232448}
SHARED_BYTES |= {"sm_100": 232448, "sm_120": 101376}  # (sm_89, sm_120 measured)


def multiprocessors(device) -> int:
    """The SMs of the CUDA `device` (times a binary's `Resources.ctas_per_sm`: the
    CTAs the device holds at once)."""
    import torch

    return torch.cuda.get_device_properties(device).multi_processor_count


def cuda_arch(device=None) -> str | None:
    """`sm_<major><minor>` of the CUDA `device`; of the current device for None when
    CUDA is initialized, else None (then never initializes CUDA)."""
    import torch

    if device is None and not (
        torch.cuda.is_available() and torch.cuda.is_initialized()
    ):
        return None
    maj, mi = torch.cuda.get_device_capability(device)
    return f"sm_{maj}{mi}"


#: the lowering target of a module whose kernels are never lowered (Tracks): the
#: device's own, whatever the device (`prepare_lowering`, `lowering_target`)
OWN = "own"
#: the lowering target of the kernels of the modules imported inside `lowering_target`
_TARGET = contextvars.ContextVar("dmap_module_target", default=None)


@contextmanager
def lowering_target(target: str | None):
    """The generated modules imported inside are of kernels lowered for `target` (None,
    outside: the default; `OWN`: never lowered): the early setup at their import asks
    for it (`prepare_lowering`). A generator kernel names its `launch.target`."""
    token = _TARGET.set(target)
    try:
        yield
    finally:
        _TARGET.reset(token)


def prepare_lowering(arch: str | None, target: str | None = None) -> None:
    """The lowering's early setup: Triton's stage hook set ahead
    of any kernel built or loaded where the installed default backend (`get_backend()`)
    lowers `target` (None: its default; `OWN`: the device's own, never lowered) on a
    device of `arch`, by that backend's own `lowering` (the stock's: where the target is
    not `arch`, by default sm_89 on a `v2f32_codegen`), nothing elsewhere. Every kernel
    the process compiles from then on, another library's too, is keyed with it, so a
    cache built by another process is hit. A hook another caller set, or a target the
    device refuses, sets nothing: the backend's refusal, raised before the slot is
    written, is caught here and left to the launch that lowers. The generated-module
    loader runs it at each import, with the module's target (`lowering_target`), and
    an application with its device's default before its own Triton kernels run (the
    pipeline's reconstruct, before the matcher's)."""
    if target == OWN:
        return
    try:
        get_backend().lowering(target, arch)
    except Refused:
        pass  # (refused again by the launch that asks for it)


@contextmanager
def use_backend(backend, name: str = "triton"):
    """Install `backend` under `name` for a scope, restoring the previous one even on
    failure (the default slot's option cache with it).

    Scopes may nest. Do not overlap them across threads or use a CompileCache's
    in-memory entries across different backends installed as one name.
    """
    global _BACKEND, _OPTIONS
    previous, previous_options = _INSTALLED.get(name), _OPTIONS
    _INSTALLED[name] = backend
    if name == "triton":
        _BACKEND, _OPTIONS = backend, _options_for(backend)
    try:
        yield backend
    finally:
        if previous is None:
            del _INSTALLED[name]
        else:
            _INSTALLED[name] = previous
        if name == "triton":
            _BACKEND, _OPTIONS = previous, previous_options


@lru_cache(maxsize=32)
def _fixed_launch(num_warps: int) -> FixedLaunch:
    return FixedLaunch(num_warps)


def fixed_options(num_warps: int, backend: str = "triton"):
    """Cached qualified warp geometry on the backend `backend` (`qualified_options`)."""
    return qualified_options(_fixed_launch(num_warps), backend)
