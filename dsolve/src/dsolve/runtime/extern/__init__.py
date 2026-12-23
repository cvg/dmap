# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Extern primitives: hand-written or library kernels the generated stages call (the
fp64 Cholesky, chol32ir's guard with no n x n temporary (`jacobi`), cuDSS's sparse
fp64 Cholesky of the optional extra), and the runtime's one module of Triton's and
torch's internals and process-wide switches (`internals`: the library workspace
queries, the fp32 matmul precision around library products, the capture audit's
record)."""

from __future__ import annotations
