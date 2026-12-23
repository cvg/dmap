# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""cuDSS's stream-ordered device callbacks over torch's caching allocator.

cuDSS retains nonzero allocations through warm factor/solve calls. The C shims
handle zero-size requests without entering Python; diagnostics count real calls.
Callback owners survive data and handle destruction, including failed teardown.
"""

import ctypes as C
import functools

import torch

from dsolve.compiler.buffers import blocks, check_capacity
from dsolve.compiler.host_memory import host_available
from dsolve.errors import Refusal, Refused


def _short(error) -> bool:
    """Whether the callback's `error` refused memory (the device's out of memory, or
    its request's refusal, a check of the bytes asked): cuDSS's failed call is then a
    refusal by capacity (`SparseCholesky._execute`), not a
    setting's."""
    return isinstance(error, (torch.OutOfMemoryError, Refused))


ALLOC = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(C.c_void_p), C.c_size_t, C.c_void_p)
FREE = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p)


class Handler(C.Structure):
    _fields_ = [
        ("ctx", C.c_void_p),
        ("alloc", ALLOC),
        ("free", FREE),
        ("name", C.c_char * 64),
    ]


SHIMS = """
#include <stddef.h>
typedef struct {
    void *ctx;
    int (*alloc)(void *, void **, size_t, void *);
    int (*free)(void *, void *, size_t, void *);
} Callbacks;
int alloc(void *ctx, void **ptr, size_t size, void *stream) {
    if (!size) { *ptr = NULL; return 0; }
    Callbacks *c = ctx;
    return c->alloc(NULL, ptr, size, stream);
}
int release(void *ctx, void *ptr, size_t size, void *stream) {
    if (!ptr) return 0;
    Callbacks *c = ctx;
    return c->free(NULL, ptr, size, stream);
}
"""


@functools.cache
def shims():
    return C.CDLL(shared_library(SHIMS, "dmap_cudss_allocator"))


def shared_library(src: str, name: str) -> str:
    """The path of the C `src` built as a shared library in Triton's cache: Triton's
    `compile_so_from_src` (3.8 on), or on Triton 3.7, which builds Python modules only,
    its `_build` under a cache key of the source and the platform."""
    from triton.runtime import build

    if hasattr(build, "compile_so_from_src"):
        return build.compile_so_from_src(src, name)
    import hashlib
    import os
    import sysconfig
    import tempfile

    from triton.runtime.cache import get_cache_manager

    key = hashlib.sha256((src + build.platform_key()).encode()).hexdigest()
    cache = get_cache_manager(key)
    so = f"{name}{sysconfig.get_config_var('EXT_SUFFIX')}"
    if (path := cache.get_file(so)) is not None:
        return path
    with tempfile.TemporaryDirectory() as tmp:
        c = os.path.join(tmp, f"{name}.c")
        with open(c, "w") as f:
            f.write(src)
        with open(build._build(name, c, tmp, [], [], [], []), "rb") as f:
            return cache.put(f.read(), so, binary=True)


class Allocator:
    def __init__(self, device):
        self.device = device
        self.live, self.errors, self.short = {}, [], []
        self.held = self.peak = self.allocations = self.frees = 0
        self.callbacks = Handler(None, ALLOC(self.alloc), FREE(self.free), b"torch")
        lib = shims()
        self.handler = Handler(
            C.addressof(self.callbacks),
            ALLOC(("alloc", lib)),
            FREE(("release", lib)),
            b"dsolve torch",
        )

    def __capture_children__(self):
        return {ptr: row[0] for ptr, row in self.live.items()}

    def alloc(self, ctx, destination, size, stream):
        try:
            check_capacity(
                "sparse factor",
                "cuDSS allocation",
                blocks(size),
                self.device,
                "a smaller problem",
                incremental=True,
            )
            with (
                torch.cuda.device(self.device),
                torch.cuda.stream(
                    torch.cuda.ExternalStream(int(stream or 0), self.device)
                ),
            ):
                before = torch.cuda.memory_allocated(self.device)
                tensor = torch.empty(size, dtype=torch.uint8, device=self.device)
                capacity = torch.cuda.memory_allocated(self.device) - before
            self.live[tensor.data_ptr()] = (tensor, capacity)
            self.held += capacity
            self.peak = max(self.peak, self.held)
            self.allocations += 1
            destination[0] = tensor.data_ptr()
            return 0
        except BaseException as error:
            self.errors.append(repr(error))
            if _short(error):  # (memory refused: `SparseCholesky._execute`)
                self.short.append(repr(error))
            return 1

    def free(self, ctx, ptr, size, stream):
        try:
            # cuDSS may free on a different stream. Finish its last reader before
            # releasing the tensor; no free occurs warm.
            torch.cuda.ExternalStream(int(stream or 0), self.device).synchronize()
            _, capacity = self.live.pop(ptr)
            self.held -= capacity
            self.frees += 1
            return 0
        except BaseException as error:
            self.errors.append(repr(error))
            return 1

    def host_estimate(self, size):
        """Refuse a factorisation whose estimated host peak passes the free memory."""
        free = host_available()
        if size > free:
            why = f"above the {free} bytes of host memory available"
            asked = f"a factorisation's host peak of {size} bytes"
            raise Refused(
                [Refusal("not_built", "sparse factor", asked, why, "a smaller problem")]
            )

    def close(self):
        if self.live:
            raise RuntimeError("cuDSS destroyed with live device allocations")

    def diagnostics(self):
        return dict(
            allocator="torch bridge",
            external_peak=self.peak,
            held=self.held,
            allocations=self.allocations,
            frees=self.frees,
            errors=self.errors,
        )
