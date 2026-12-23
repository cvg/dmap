# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The runtime's reliance on torch's internals and its process-wide
switches, in one place (the compiler's: `dsolve.compiler.kernel.internals`, which holds the
tested Triton set and the admission's release of cached blocks).

    ensure_dynamo()       import torch._dynamo once on an isolated thread
    potrf_workspace_bytes(n, dtype, index)
                          cuSOLVER's potrf workspace for an (n, n) Cholesky, by
                          cuSOLVER's own size query through ctypes on the library torch
                          loaded (its docstring names the ABI it assumes)
    cublas_workspace_bytes()
                          torch's cuBLAS workspace (torch's private
                          `_cuda_getCublasWorkspaceSize`)
    fp32_matmul(tf32=)    cuBLAS's fp32 matmul precision (torch's process-wide
                          `fp32_precision`) set for the block and restored on exit:
                          `chol32ir`'s products at IEEE precision
                          (`runtime.linear_solve`)

A query whose library or symbol is missing is refused by name (`dsolve.errors.Refused`,
not_built), never a bare OSError or AttributeError.

The single-threaded contract. `fp32_matmul` switches a process-wide setting for a
window and restores it on exit, under one module lock, `SWITCHES` (reentrant: windows
nest): two threads' windows never interleave, so each restores what it found. The lock
does not reach code outside dsolve: torch's precision is the process's, so another
thread's matmul inside a window runs at its precision. A process runs one solve at a
time. `SWITCHES` also guards the import in `ensure_dynamo`.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import sys
import threading
from contextvars import Context
from inspect import signature

import torch

from ...precision import SWITCHES, fp32_matmul
from ...errors import Refusal, Refused


_CONTEXT_PARAM = {"context"} & signature(threading.Thread).parameters.keys()


def ensure_dynamo() -> None:
    """Import torch._dynamo once on a fresh stack and context to isolate FX's cycle."""
    with SWITCHES:
        if "torch._dynamo" in sys.modules:
            return

        def load():
            try:
                import torch._dynamo  # noqa: F401
            except BaseException as error:
                errors.append(error)

        errors = []
        worker = threading.Thread(target=load, **{k: Context() for k in _CONTEXT_PARAM})
        worker.start()
        worker.join()
        if errors:
            raise errors.pop()


#: the cuSOLVER entry points the potrf workspace query calls
POTRF_SYMBOLS = (
    "cusolverDnCreate",
    "cusolverDnCreateParams",
    "cusolverDnXpotrf_bufferSize",
    "cusolverDnDestroyParams",
    "cusolverDnDestroy",
)


def _unavailable(what: str, requested: str, reason: str) -> Refused:
    return Refused(
        [
            Refusal(
                "not_built",
                what,
                requested,
                reason,
                "a Linux process with torch's CUDA build (it loads libcusolver.so and "
                "cuBLAS), or the CPU",
            )
        ]
    )


@functools.cache
def potrf_workspace_bytes(
    n: int, dtype: torch.dtype, index: int, maps: str = "/proc/self/maps"
) -> int:
    """cuSOLVER's potrf device workspace in bytes for an (n, n) `dtype` Cholesky on
    CUDA device `index`: the size query torch's `cholesky_ex` makes
    (cusolverDnXpotrf_bufferSize), called through ctypes on the cuSOLVER build torch
    loaded.

    ABI assumed: Linux, where `maps` (/proc/self/maps) lists the process's mapped
    libraries and names the libcusolver.so torch loaded; cuSOLVER's 64-bit API, every
    call returning a cusolverStatus_t (0: success): cusolverDnCreate(handle*),
    cusolverDnCreateParams(params*), cusolverDnXpotrf_bufferSize(handle, params, uplo,
    int64 n, cudaDataType, A, int64 lda, cudaDataType, size_t* device, size_t* host)
    with uplo lower (0) and lda n (torch's call on its column-major copy), CUDA_R_64F 1
    and CUDA_R_32F 0; cusolverDnDestroyParams(params), cusolverDnDestroy(handle). A
    missing maps file, library or symbol is refused by name; a failed status raises
    RuntimeError."""
    what, req = "cuSOLVER's potrf workspace query", f"an ({n}, {n}) {dtype} Cholesky"
    try:
        with open(maps) as f:
            path = next((ln.split()[-1] for ln in f if "/libcusolver.so" in ln), None)
    except OSError as e:
        raise _unavailable(what, req, f"no process map {maps} ({e})") from e
    if path is None:
        raise _unavailable(
            what, req, "no libcusolver.so in this process (torch's CUDA build loads it)"
        )
    try:
        lib = ctypes.CDLL(path)
        fn = {s: getattr(lib, s) for s in POTRF_SYMBOLS}
    except (OSError, AttributeError) as e:
        raise _unavailable(what, req, f"{path}: {e}") from e
    h, p, dev_b, host_b = (
        ctypes.c_void_p(),
        ctypes.c_void_p(),
        ctypes.c_size_t(),
        ctypes.c_size_t(),
    )
    t = {torch.float64: 1, torch.float32: 0}[dtype]  # CUDA_R_64F, CUDA_R_32F
    with torch.cuda.device(index):
        st = [
            fn["cusolverDnCreate"](ctypes.byref(h)),
            fn["cusolverDnCreateParams"](ctypes.byref(p)),
        ]
        if not any(st):  # lower (0), lda n: torch's call on its column-major copy
            st.append(
                fn["cusolverDnXpotrf_bufferSize"](
                    h,
                    p,
                    0,
                    ctypes.c_int64(n),
                    t,
                    None,
                    ctypes.c_int64(n),
                    t,
                    ctypes.byref(dev_b),
                    ctypes.byref(host_b),
                )
            )
        st += [
            fn["cusolverDnDestroyParams"](p) if p.value else 0,
            fn["cusolverDnDestroy"](h) if h.value else 0,
        ]
    if any(st):
        raise RuntimeError(
            f"potrf_workspace_bytes: cuSOLVER status {st} (create, params, bufferSize, "
            "destroy x2)"
        )
    return int(dev_b.value)


def cublas_workspace_bytes() -> int:
    """The bytes of torch's cuBLAS workspace a stream's first cuBLAS call makes (torch's
    private `torch._C._cuda_getCublasWorkspaceSize`); refused by name where this torch
    lacks it."""
    size = getattr(torch._C, "_cuda_getCublasWorkspaceSize", None)
    if size is None:
        raise _unavailable(
            "torch's cuBLAS workspace query",
            "the cuBLAS workspace size",
            "this torch has no torch._C._cuda_getCublasWorkspaceSize",
        )
    return int(size())


def cublas_call_bytes(device) -> int:
    """Workspace taken and returned by each BLAS call on the running stack.

    Probe once per device and effective workspace size, before capture, in an
    owned stream and pool. No workspace survives the probe. The cumulative
    requested counter leaves the caller's peak measurement intact.
    No version or environment string decides the allocation's lifetime.
    """
    dev = torch.device(device)
    if dev.type != "cuda":
        return 0
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    return _cublas_call_bytes(index, cublas_workspace_bytes())


@contextlib.contextmanager
def _cublas_probe(index):
    """Own the probe's stream and pool, releasing only its BLAS workspaces.

    PyTorch exports this per-stream cleanup for CUDA graph capture. A private
    native stream avoids reusing a caller's pooled stream or clearing its handles.
    The pool returns the probe's cached blocks without flushing other allocations.
    """
    symbol = "_ZN2at4cuda30clearCublasWorkspacesForStreamEP11CUstream_st"
    try:
        lib = ctypes.CDLL(torch.__path__[0] + "/lib/libtorch_cuda.so")
        release = getattr(lib, symbol)
    except (OSError, AttributeError) as e:
        raise _unavailable("cuBLAS probe cleanup", symbol, str(e)) from e
    release.argtypes, release.restype = [ctypes.c_void_p], None
    runtime, pointer = torch.cuda.cudart(), ctypes.c_void_p()
    torch.cuda.check_error(runtime.cudaStreamCreate(ctypes.addressof(pointer)))
    pool = None
    try:
        pool = torch.cuda.MemPool()
        stream = torch.cuda.ExternalStream(pointer.value, device=index)
        with torch.cuda.stream(stream), torch.cuda.use_mem_pool(pool):
            try:
                yield
            finally:
                stream.synchronize()
                release(pointer)
    finally:
        del pool
        torch.cuda.check_error(runtime.cudaStreamDestroy(pointer.value))


@functools.cache
def _cublas_call_bytes(index: int, size: int) -> int:
    with SWITCHES, torch.cuda.device(index), _cublas_probe(index):
        a = out = None
        try:
            a = torch.eye(2, dtype=torch.float64, device=index)
            out = torch.empty_like(a)
            torch.mm(a, a, out=out)
            before = torch.cuda.memory_stats(index)
            torch.mm(a, a, out=out)
            after = torch.cuda.memory_stats(index)
        finally:
            del a, out
    taken = (
        after["requested_bytes.all.allocated"] - before["requested_bytes.all.allocated"]
    )
    kept = after["requested_bytes.all.current"] - before["requested_bytes.all.current"]
    if kept != 0 or taken not in (0, size):
        raise _unavailable(
            "torch's cuBLAS workspace lifetime probe",
            f"a resident workspace or a {size}-byte transient",
            f"the second BLAS call took {taken} bytes and kept {kept}",
        )
    return taken


__all__ = [
    "POTRF_SYMBOLS",
    "SWITCHES",
    "cublas_workspace_bytes",
    "cublas_call_bytes",
    "ensure_dynamo",
    "fp32_matmul",
    "potrf_workspace_bytes",
]
