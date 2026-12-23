# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Scalar expression graphs: what an objective's residual and a camera model's
projection are written in.

A `Graph` holds deduplicated nodes (`Expr`); the operations below build nodes when given
nodes and compute values when given numbers, NumPy arrays or torch tensors. `diff` and
`jacobian` differentiate a graph, `subs` and `replace` rewrite one, `evaluate` computes
one. The compiler-facing operations (casts, the RADIAL model's implicit inverse,
correctly rounded division, cut points, graph traversal) are in `dsolve.expr.core`.
"""

from __future__ import annotations

from .core import *  # noqa: F403

__all__ = [
    "Expr",
    "Graph",
    "sqrt_rn",
    "sqrt",
    "detach",
    "log",
    "log1p",
    "exp",
    "sin",
    "cos",
    "atan",
    "cube",
    "maximum",
    "minimum",
    "where",
    "finite",
    "lt",
    "le",
    "gt",
    "ge",
    "land",
    "lor",
    "diff",
    "jacobian",
    "subs",
    "replace",
    "evaluate",
]

__all__ += ['cast', 'div_rn', 'recip_clamped']

from dsolve.expr.observations import in_image_certainty, normalized_pixels, store_values
__all__ += ['in_image_certainty', 'normalized_pixels', 'store_values']

__all__ += ['StoreTransform']


def __getattr__(name):
    if name == 'StoreTransform':
        from dsolve.compiler.store import StoreTransform
        return StoreTransform
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
