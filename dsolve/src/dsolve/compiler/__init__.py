# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""From a problem to generated kernels and the objects that launch them: the logical
plan and its covers (`plan`), the generated classes (`generator`), the kernel IR with
its pass pipeline, the printers (Triton and Gluon), the verifier, loader and compile
cache.

The compile/run split. This package holds the kernels and their launch objects. The
runtime (`dsolve.runtime`) orchestrates them: it loads the inputs, calls the launches in
order, keeps the trust region's state and decisions (`runtime.trust_region`,
`runtime.driver`), runs the linear solve and its fp64 retry (`runtime.linear_solve`),
captures the iterations as CUDA graphs and returns the Solution. A compiler object never
decides when it runs, and never imports the runtime. The trust-region carrier is the
one runtime module with kernels of its own, printed through this package."""
