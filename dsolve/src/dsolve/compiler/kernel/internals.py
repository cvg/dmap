# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The compiler's reliance on Triton's internals and its one process-wide side effect,
in one place (the runtime's: `dsolve.runtime.extern.internals`).

    TESTED_TRITON         the tested Triton series (3.8.x and 3.9.x): the internals
                          below are used on these only
    triton_tested()       the running Triton is one of them
    set_function_hash(fn, text) a JIT function's hash (`JITFunction.hash`, what its
                          `cache_key` returns once set: the key of its compiled
                          binaries) from its module's text digest `text`, its name and
                          its first line, so its first launch skips Triton's own hash, a
                          walk over the function's AST and its callees' (Triton 3.8:
                          40-100 ms over the ~25 kernels of a first dense solve). On
                          another Triton nothing is set: Triton hashes the function
                          itself (the slower first launch)
    release_cached()      torch's caching allocator's unused blocks released to the
                          device (`torch.cuda.empty_cache`): before an admission
                          measures the free memory again, when a request does not fit,
                          outside a capture (`buffers.check_capacity`). The
                          release is the process's: every thread's unused cached blocks
                          go back (a later allocation of theirs pays cudaMalloc again;
                          no value changes), and the free memory measured counts every
                          thread's allocations. A process admits one scene at a time
                          (`dsolve.runtime.extern.internals`, the single-threaded
                          contract)
    lower_ptx_at_options_arch()
                          Triton's stage hook (`add_stages_inspection_hook`) set once in
                          a process when a launch lowers for another target
                          (`TritonBackend.lowering`), and ahead of any kernel where a
                          module's target or the device's default lowers
                          (`backend.prepare_lowering`: a generated module's import,
                          the pipeline's reconstruct, which keep another caller's
                          hook, the launch that lowers refusing it): the PTX of any
                          CUDA kernel whose options' `arch` is not the device's is
                          lowered for it (the binary the device's); its key joins every
                          kernel's cache key from then on (one compiled before compiles
                          again, alike)
    compile_side_by_side(calls)
                          the binaries of launch signatures not compiled yet, compiled
                          into Triton's disk cache at once, a forked process each
                          (`COMPILE_WORKERS` at once), loading nothing: the calls then
                          read them as disk hits (an admission's candidates,
                          `JITToolchain.compile_ahead`)
"""

from __future__ import annotations

import contextlib
import ctypes
from functools import cache
import hashlib
import os
import threading
import time

import torch
import triton

#: the Triton releases (a release, or a "major.minor" series) dsolve is tested on
TESTED_TRITON = ("3.8", "3.9")


def triton_tested(version: str | None = None) -> bool:
    """`version` (default: the running Triton's) is in a release of `TESTED_TRITON`."""
    v = triton.__version__ if version is None else version
    return any(v == t or v.startswith(t + ".") for t in TESTED_TRITON)


def release_cached() -> None:
    """Torch's caching allocator's unused blocks released, every device's (the module
    docstring)."""
    torch.cuda.empty_cache()


@cache
def _cuda_driver():
    return ctypes.CDLL("libcuda.so.1")


def current_cuda_context():
    """Resident functions belong to a CUDA context. Disk artifacts do not."""
    if not torch.cuda.is_initialized():
        return None
    ctx = ctypes.c_void_p()
    status = _cuda_driver().cuCtxGetCurrent(ctypes.byref(ctx))
    if status:
        raise RuntimeError(f"cuCtxGetCurrent returned {status}")
    return torch.cuda.current_device(), ctx.value


def function_shared(function):
    """Read the loaded function's static bytes and applied maximum dynamic bytes."""

    def attribute(number):
        value = ctypes.c_int()
        status = _cuda_driver().cuFuncGetAttribute(
            ctypes.byref(value), number, ctypes.c_void_p(function)
        )
        if status:
            raise RuntimeError(f"cuFuncGetAttribute({number}) returned {status}")
        return value.value

    return attribute(1), attribute(8)


def opt_in_shared(function, dynamic: int) -> None:
    """Apply CUDA dynamic shared-memory opt-in when static + dynamic exceeds 48 KB."""
    if not dynamic:
        return
    static, maximum = function_shared(function)
    if dynamic > maximum:
        from triton.runtime.errors import OutOfResources

        limit = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).shared_memory_per_block_optin
        if static + dynamic > limit:
            raise OutOfResources(static + dynamic, limit, "shared memory")
        st = _cuda_driver().cuFuncSetAttribute(
            ctypes.c_void_p(function), 8, ctypes.c_int(dynamic)
        )
        if st:
            raise RuntimeError(f"cuFuncSetAttribute(8, {dynamic}) returned {st}")


@contextlib.contextmanager
def gluon_specialization(name, *, compiling=False):
    """Compilation refuses any failure; driver-facing stages refuse only resources."""
    from triton.runtime.errors import OutOfResources

    from dsolve.errors import refuse_setting

    try:
        yield
    except Exception if compiling else OutOfResources as exc:
        raise refuse_setting(
            "Gluon member",
            name,
            str(exc),
            "use a supported specialization or the stock member",
        ) from exc


@contextlib.contextmanager
def pool_compilation(enabled):
    """Declare the external tail even when Triton allocated no shared storage.
    Only a pooled function's compilation takes this scoped stage hook; the prior
    lowering hook still runs, and its cache key remains part of this one's.
    """
    if not enabled:
        yield
        return
    from .shared import MARK

    runtime = triton.knobs.runtime
    previous = runtime.add_stages_inspection_hook

    def stages_hook(
        backend=None, stages=None, options=None, language=None, capability=None
    ):
        if stages is None:
            key = previous() if previous else ("", "")
            return key[0] + "dmap_shared_pool", key[1] + "dmap_shared_pool"
        if previous:
            previous(backend, stages, options, language, capability)
        emit = stages["ptx"]

        def ptx(src, md):
            text = emit(src, md)
            if MARK in text and ".b8 global_smem[]" not in text:
                text = text.replace(
                    ".address_size 64",
                    ".address_size 64\n.extern .shared .align 16 .b8 global_smem[];",
                    1,
                )
            return text

        stages["ptx"] = ptx

    with runtime.scope():
        runtime.add_stages_inspection_hook = stages_hook
        yield


def prepare_pool(binary):
    """Size a declared tail and repack launch metadata before the first load."""
    from triton.compiler.compiler import make_backend

    from .shared import pool_bytes, shared_bytes

    if hasattr(binary, "_dmap_pool_prepared"):
        return
    if pool_bytes(binary.asm["ptx"]):
        if binary.module is not None:
            raise RuntimeError("shared pool must be sized before the first load")
        binary.metadata = binary.metadata._replace(shared=shared_bytes(binary))
        binary.packed_metadata = make_backend(binary.metadata.target).pack_metadata(
            binary.metadata
        )
        binary._dmap_pool_prepared = True


def function_occupancy(function, warps, shared):
    """CUDA's CTA limit from this binary's registers, shared bytes and device limits."""
    blocks = ctypes.c_int()
    status = _cuda_driver().cuOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(blocks),
        ctypes.c_void_p(function),
        warps * 32,
        ctypes.c_size_t(shared),
    )
    if status:
        raise RuntimeError(f"cuOccupancyMaxActiveBlocksPerMultiprocessor: {status}")
    return blocks.value


def prepare_shared_on_load(fn, *, pooled=""):
    """Apply the static + dynamic shared limit before the JIT caches a binary.
    The binder installs its compiler on the first specialization for each device.
    Disk hits and cold launches pass through the same specialization cache miss.
    `pooled`: the module's pooled entries by name (the functions whose text declares a
    dynamic shared pool, `loader._pool_entries`), "" where it declares none. On an
    untested Triton a pooled module is refused by them, before the binder is read.
    """
    if not triton_tested():
        if pooled:
            from dsolve.errors import refuse_setting

            raise refuse_setting(
                "shared pool",
                pooled,
                "its dynamic shared pool needs dsolve's load hook, set on Triton "
                f"{' and '.join(TESTED_TRITON)} only "
                f"(this is Triton {triton.__version__})",
                "use a member without a dynamic shared pool, or Triton "
                f"{' or '.join(TESTED_TRITON)}",
            )
        return
    if pooled:
        fn._dmap_pooled = True
    make_binder = fn.device_caches.default_factory

    def bind():
        binder = make_binder()
        compile_binary = fn.compile

        def compile_loaded(*args, **kwargs):
            with (
                gluon_specialization(fn.__name__, compiling=True),
                pool_compilation(pooled),
            ):
                binary = compile_binary(*args, **kwargs)
            with gluon_specialization(fn.__name__):
                if pooled:
                    prepare_pool(binary)
                binary.run  # load the CUDA function
                opt_in_shared(binary.function, binary.metadata.shared)
                return binary

        fn.compile = compile_loaded
        return binder

    fn.device_caches.default_factory = bind


def set_function_hash(fn, text: str) -> bool:
    """The hash of the JIT function `fn` (one not hashed yet, on a tested Triton) set
    from `text`, the digest of the module text that defines it; whether it was set."""
    from triton.runtime.jit import JITFunction

    if not (triton_tested() and isinstance(fn, JITFunction) and fn.hash is None):
        return False
    fn.hash = hashlib.sha256(
        f"dsolve-gen:{text}:{fn.__qualname__}:{fn.starting_line_number}".encode()
    ).hexdigest()
    return True


#: the stage hook's name and revision: the key Triton adds to a cache key, and its hash
_PTX_HOOK = "dsolve.ptx_at_options_arch/1"
_HOOK = threading.Lock()


def _ptx_at_options_arch(*args):
    if not args:  # (Triton's call for the key it adds to a cache key, and its hash)
        return _PTX_HOOK, _PTX_HOOK
    backend, stages, options, _, capability = args  # (capability: options.arch's)
    if capability != backend.target.arch and "ptx" in stages:  # (a PTX pipeline's)
        stages["ptx"] = lambda src, md: backend.make_ptx(src, md, options, capability)


def lower_ptx_at_options_arch() -> None:
    """Triton's stage hook set to `_ptx_at_options_arch` once, under `_HOOK` (the
    module docstring); refused by name, before the slot is written, when another hook
    holds Triton's one slot."""
    from dsolve.errors import refuse_setting

    runtime = triton.knobs.runtime
    with _HOOK:
        if runtime.add_stages_inspection_hook is _ptx_at_options_arch:
            return
        if runtime.add_stages_inspection_hook is not None:
            raise refuse_setting(
                "the lowering target",
                repr(runtime.add_stages_inspection_hook),
                "Triton's stage hook is set by another caller: the target's PTX "
                "stage needs it",
                "name the device's own target (it needs no hook), or unset that hook",
            )
        runtime.add_stages_inspection_hook = _ptx_at_options_arch


#: how many compiles `compile_side_by_side` runs at once: None, the CPUs this
#: process may use (`os.sched_getaffinity`) up to 8; 1, each in its own call as before
COMPILE_WORKERS: int | None = None
#: the longest `compile_side_by_side` waits for its processes (a safety bound: the
#: calls it leaves compile in their own calls)
SIDE_BY_SIDE_S = 600.0


def compile_workers() -> int:
    """`COMPILE_WORKERS`, or its default."""
    n = COMPILE_WORKERS
    return max(1, min(8, len(os.sched_getaffinity(0))) if n is None else n)


def compile_side_by_side(calls) -> int:
    """Each `(kernel, args, options)` call's binary, the one `kernel.run(*args,
    grid=(1,), warmup=True, **options)` compiles, compiled into Triton's disk cache side
    by side (the module docstring); how many compiled. A call compiled already (in
    this process or on disk), every call on another Triton, and a lone one are left to
    their own calls. A process compiles one binary and its compile alone, under its
    kernel's own stage hook (`pool_compilation`); one that fails costs its time only:
    its call compiles again and refuses as it did."""
    if not triton_tested() or (workers := compile_workers()) < 2:
        return 0
    jobs = [job for call in calls if (job := _cold(*call)) is not None]
    if len(jobs) > 1:
        _fork_each(jobs, workers)
    return len(jobs) if len(jobs) > 1 else 0


def _cold(kernel, args, options):
    """(source, target, options, pooled) of the binary a call compiles, or None."""
    from triton._C.libtriton import get_cache_invalidating_env_vars
    from triton.runtime.cache import get_cache_key, get_cache_manager

    from .backend import JITToolchain

    made = []

    def capture(key, signature, device, constexprs, opts, attrs, warmup):
        target, backend = kernel.device_caches[device][2:4]
        src = kernel.ASTSource(kernel, signature, constexprs, attrs)
        made.append((src, target, backend, opts))

    kernel._do_compile = capture  # (the JIT's compile of a miss, this call's only)
    try:
        JITToolchain.compile_entry(kernel, args, options)
    except Exception:
        return None  # (its own call raises it)
    finally:
        del kernel._do_compile
    if not made or triton.knobs.compilation.always_compile:
        return None
    src, target, backend, opts = made[0]
    pooled = hasattr(kernel, "_dmap_pooled")
    with pool_compilation(pooled):  # (Triton's compile key, `triton.compile`'s)
        # (the environment read as Triton's own cache identity reads it: no mode set)
        key = get_cache_key(src, backend, opts, get_cache_invalidating_env_vars())
        if (hook := triton.knobs.runtime.add_stages_inspection_hook) is not None:
            key += hook()[0]
    name = f"{src.name[:150]}.json"
    cached = get_cache_manager(hashlib.sha256(key.encode()).hexdigest())
    if cached.get_file(name) is not None:  # (read by its call, unless a file is gone)
        return None
    return src, target, opts, pooled


def _fork_each(jobs, workers):
    import select
    import signal
    import warnings

    pending, running = list(jobs), {}
    end = time.monotonic() + SIDE_BY_SIDE_S
    try:
        while pending or running:
            while pending and len(running) < workers:
                job = pending.pop(0)
                # The child keeps the write end until it is gone. (os.pidfd_open is
                # missing from the Pythons that conda and uv install.)
                done, held = os.pipe()
                with warnings.catch_warnings():
                    # (a threaded process's fork: the child compiles, CUDA untouched)
                    warnings.simplefilter("ignore", DeprecationWarning)
                    pid = os.fork()
                if pid == 0:
                    _compile_and_exit(*job)
                os.close(held)
                running[done] = pid
            left = max(0.0, end - time.monotonic())
            ended, _, _ = select.select(list(running), [], [], left)
            if not ended:
                return
            for fd in ended:
                os.waitpid(running.pop(fd), 0)
                os.close(fd)
    finally:
        for fd, pid in running.items():
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            os.close(fd)


def _compile_and_exit(src, target, options, pooled):
    try:
        from triton.compiler.compiler import compile

        with pool_compilation(pooled):
            compile(src, target=target, options=options.__dict__)
    finally:
        os._exit(0)


__all__ = [
    "COMPILE_WORKERS",
    "TESTED_TRITON",
    "compile_side_by_side",
    "compile_workers",
    "lower_ptx_at_options_arch",
    "release_cached",
    "set_function_hash",
    "triton_tested",
]
