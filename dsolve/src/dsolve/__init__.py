# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Nonlinear least squares with explicit reuse of a class and its prepared scenes."""

__version__ = "0.1.0"

from dsolve.errors import Refusal, Refused
from dsolve.factors.loss import Runtime
from dsolve.problem import Problem, Rows, lower, upper
from dsolve.cameras import Camera
from dsolve.compiler.kernel.backend import cuda_arch, prepare_lowering
from dsolve.compiler.buffers import admit_host
from dsolve.errors import Collector, refuse_setting
from dsolve.problem import CameraRows, Gauge, Phase
from dsolve.runtime.solution import Solution
from dsolve.solver import TrustRegion

from . import cameras, expr, factors, geometry, problem, solver

# The root offers what dsolve's code imports from it and what a shipped README, doc or
# example uses. Collector, Compiled, lower, upper, solver, admit_host, cuda_arch,
# prepare_lowering, refuse_setting and fp32_matmul stay importable here and from
# their modules.
__all__ = [
    "Problem",
    "compile",
    "solve",
    "Scene",
    "Solution",
    "Refused",
    "Refusal",
    "Camera",
    "CameraRows",
    "Gauge",
    "Phase",
    "TrustRegion",
    "Runtime",
    "geometry",
    "expr",
    "cameras",
    "factors",
    "problem",
    "dense",
]

_LAZY = {
    'dense': ('dsolve.dense', None),
    'fp32_matmul': ('dsolve.precision', 'fp32_matmul'),
    'Compiled': ('dsolve._solve', 'Compiled'),
    'Scene': ('dsolve._solve', 'Scene'),
    'compile': ('dsolve._solve', 'compile'),
    'solve': ('dsolve._solve', 'solve'),
    'prepare': ('dsolve.runtime.prepared', 'prepare'),
    'Prepared': ('dsolve.runtime.prepared', 'Prepared'),
    'Params': ('dsolve.runtime.prepared', 'Params'),
    'Hints': ('dsolve.compiler.plan.select', 'Hints'),
}


def __getattr__(name):
    from importlib import import_module

    if name not in _LAZY:
        raise AttributeError(f"module 'dsolve' has no attribute {name!r}")
    module, attr = _LAZY[name]
    value = import_module(module)
    return value if attr is None else getattr(value, attr)
