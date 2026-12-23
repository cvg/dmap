# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""`torch.compile` of a model's modules: the one place this package calls it.

A mode with CUDA graphs records a graph in the first calls of each input shape. The
compile before them leaves dead reference cycles, and some own Triton kernels (the
candidates its autotuning measured). Python's garbage collector frees them at a moment
of its own, and a freed kernel unloads its CUDA module. Inside a recording that call is
refused and the recording is lost: "operation failed due to a previous error during
capture". So no cycle is collected while a compiled module runs.

`dsolve.runtime.capture.frozen_gc` keeps the same rule for the solver's own graphs, where
a collection is an error. Here one may start: `torch.compile` collects between its
steps.
"""

from __future__ import annotations

import contextlib
import functools
import gc

import torch


@contextlib.contextmanager
def collector_held():
    """Python's garbage collector off, then as it was. A collection asked for while this
    thread records a CUDA graph finds the heap frozen and frees nothing; one asked for
    between recordings runs."""
    frozen = []

    def guard(phase, info):
        if phase == "start" and torch.cuda.is_current_stream_capturing():
            gc.freeze()
            frozen.append(True)

    was = gc.isenabled()
    gc.disable()
    gc.callbacks.append(guard)
    try:
        yield
    finally:
        gc.callbacks.remove(guard)
        if frozen:
            gc.unfreeze()
        if was:
            gc.enable()


def compiled(module, mode: str):
    """`module` compiled for fixed shapes in `torch.compile`'s `mode`, as a function
    that holds the collector during each call (`collector_held`)."""
    call = torch.compile(module, dynamic=False, mode=mode)

    @functools.wraps(call, updated=())
    def run(*args, **kwargs):
        with collector_held():
            return call(*args, **kwargs)

    return run
