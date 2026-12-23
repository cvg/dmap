# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Ceres' projected Armijo search (line_search.cc: ArmijoLineSearch, CUBIC).

sample(alpha) supplies projected cost and directional derivative. The caller contracts
its step only on success, retaining the FULL step's model decrease; failure keeps the
full step. The adaptive host loop and NumPy polynomial roots require concrete scalars.
Arithmetic predicates and interpolation are injected; printing this loop on kernel
values is not supported. Projection, candidate storage and derivative evaluation belong
to the runtime.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .options import TrustRegion
from .trust_region import HOST, Ops

_DEFAULT = TrustRegion()


def poly_min(samples: list, lo: float, hi: float) -> float:
    """Ceres' MinimizeInterpolatingPolynomial (polynomial.cc): the polynomial through
    the samples' values and gradients (alpha, value, gradient, valid), minimised over
    [lo, hi] at the midpoint, the ends, the real parts of its critical points and the
    samples inside the interval."""
    rows, rhs = [], []
    n = 2 * len(samples)
    deg = n - 1
    for a, v, g, _ in samples:
        rows.append([a ** (deg - j) for j in range(deg + 1)])
        rhs.append(v)
        rows.append(
            [(deg - j) * a ** (deg - j - 1) if j < deg else 0.0 for j in range(deg + 1)]
        )
        rhs.append(g)
    A, b = np.array(rows, dtype=np.float64), np.array(rhs, dtype=np.float64)
    try:
        poly = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        poly = np.linalg.lstsq(A, b, rcond=None)[0]
    ev = lambda x: float(np.polyval(poly, x))  # noqa: E731
    best_x = 0.5 * (lo + hi)
    best = ev(best_x)
    for x in (lo, hi):
        if ev(x) < best:
            best, best_x = ev(x), x
    if len(poly) > 2:
        d = np.polyder(np.trim_zeros(poly, "f") if np.any(poly) else poly)
        if len(d) > 1:
            for root in np.roots(d):
                x = float(np.real(root))
                if lo <= x <= hi and ev(x) < best:
                    best, best_x = ev(x), x
    for a, _, _, _ in samples:
        if lo <= a <= hi and ev(a) < best:
            best, best_x = ev(a), a
    return best_x


def interp_step(init: tuple, prev, cur: tuple, lo: float, hi: float) -> float:
    """Ceres' InterpolatingPolynomialMinimizingStepSize (CUBIC): an invalid sample
    halves the step (clamped to [lo, hi]); else the minimiser of the interpolant through
    the initial point, the current and (if valid) the previous sample."""
    if not cur[3]:
        return min(max(cur[0] * 0.5, lo), hi)
    samples = [init, cur] + ([prev] if prev is not None and prev[3] else [])
    return poly_min(samples, lo, hi)


def armijo_bound(f0, g0, alpha, o: TrustRegion = _DEFAULT):
    """Armijo's sufficient-decrease bound f0 + c1 f'(0) alpha (c1:
    `line_search_sufficient_function_decrease`): a sample at alpha is accepted when its
    cost is at most this. Floats or device tensors (the generated route's search stage
    tests the full step on the device, `full_step_ok`)."""
    return f0 + o.line_search_sufficient_function_decrease * g0 * alpha


def full_step_ok(f0, g0, f1, o: TrustRegion = _DEFAULT, ops: Ops = HOST):
    """The full step's Armijo test (`armijo`'s first): f1 finite and at most
    `armijo_bound` at alpha 1; floats under `HOST`, device tensors under
    `trust_region.torch_ops()` (the same fp64 operations in order: the same
    booleans)."""
    return ops.land(ops.finite(f1), ops.le(f1, armijo_bound(f0, g0, 1.0, o)))


def armijo(
    f0: float,
    g0: float,
    f1: float,
    sample: Callable,
    dmax: Callable,
    o: TrustRegion = _DEFAULT,
    ops: Ops = HOST,
    interpolate: Callable = interp_step,
) -> tuple:
    """The search from the full step's cost `f1`: ("full", None) when it already
    satisfies Armijo, ("contracted", the accepted sample) after a contraction,
    ("failed", None) when the search gave up (the full step stands). `sample(alpha)` ->
    (alpha, cost, grad . delta, valid) at the projected point; `dmax()` -> |delta|_inf
    (read only when a contraction is needed: a host read). `o`: the line search's
    parameters (TrustRegion's `line_search_*`,
    `max_num_line_search_step_size_iterations`)."""
    bound = lambda a: armijo_bound(f0, g0, a, o)  # noqa: E731
    if full_step_ok(f0, g0, f1, o, ops):
        return "full", None
    dm = dmax()
    init = (0.0, f0, g0, True)
    prev = None
    cur = sample(1.0)
    it = 0
    while not cur[3] or cur[1] > bound(cur[0]):
        it += 1
        if it >= o.max_num_line_search_step_size_iterations:
            return "failed", None
        step = interpolate(
            init,
            prev,
            cur,
            o.max_line_search_step_contraction * cur[0],
            o.min_line_search_step_contraction * cur[0],
        )
        if step * dm < o.min_line_search_step_size:
            return "failed", None
        prev = cur
        cur = sample(step)
    return "contracted", cur


def search(f0, g0, f1, sample, dmax, install, o, counts) -> str:
    """Transactional Armijo adapter. Samples use trial storage; only a contraction
    installs a candidate, its cost and step norm. Full and failed outcomes leave the
    full step and all its summaries untouched."""
    how, cur = armijo(f0, g0, f1, sample, dmax, o)
    if how != "full":
        counts[how] += 1
    if how == "contracted":
        install(cur[0], cur[1])
    return how
