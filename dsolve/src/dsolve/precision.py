# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Process-wide torch switches shared by the solver and depth fusion.

Keep one reentrant lock for precision, capture and workspace queries. In particular,
a precision window in one thread must restore its mode before another thread enters.
"""

import contextlib
import threading

import torch

SWITCHES = threading.RLock()


@contextlib.contextmanager
def fp32_matmul(*, tf32: bool):
    """cuBLAS fp32 matmuls (and the routines torch runs through its cuBLAS handle: trsm)
    in TF32 (`tf32`) or IEEE inside the block, under `SWITCHES`; the previous setting
    restored on exit. No process-wide precision is read as an input or left behind.

    Through torch's `fp32_precision` API (torch >= 2.9), never the legacy `allow_tf32`
    flag: setting the legacy flag turns `fp32_precision` "none" into "ieee" for the rest
    of the process (a numeric-state change between two identical solves), and reading it
    after anything used the new API raises."""
    m = torch.backends.cuda.matmul
    with SWITCHES:
        prev = m.fp32_precision
        m.fp32_precision = "tf32" if tf32 else "ieee"
        try:
            yield
        finally:
            m.fp32_precision = prev
