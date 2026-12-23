# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Evaluate scalar graphs on Python numbers, NumPy arrays or torch tensors.

Python scalar operations also implement constant folding. Tensor clamps preserve a
scalar bound's exact value; selection creates scalar operands in the value tensors'
dtype and on their device.
"""

from __future__ import annotations

import math
import struct

import numpy as np

from ..ops import FactorOps, interpolate, offset

CAST_DTYPES = {"f32": "float32", "f64": "float64"}


def _scalars(*xs):
    return all(isinstance(x, (int, float, bool, np.generic)) for x in xs)


def _numpy(*xs):
    return any(isinstance(x, np.ndarray) for x in xs)


def _torch():
    import torch

    return torch


def _unary(name, a):
    if _scalars(a):
        return getattr(math, name)(a)
    if _numpy(a):
        return getattr(np, "arctan" if name == "atan" else name)(a)
    torch = _torch()
    return getattr(torch, name)(torch.as_tensor(a))


def round_to(v: float, dtype: str) -> float:
    """Round a Python float to the requested storage precision without loading a tensor
    library."""
    if dtype not in CAST_DTYPES:
        raise ValueError(f"cast: dtype {dtype!r}, one of {sorted(CAST_DTYPES)}")
    if dtype == "f64":
        return float(v)
    try:
        return struct.unpack("f", struct.pack("f", v))[0]
    except OverflowError:
        return math.copysign(math.inf, v)


class Eval(FactorOps):
    def add(self, a, b):
        return a + b

    def sub(self, a, b):
        return a - b

    def mul(self, a, b):
        return a * b

    def div(self, a, b):
        return a / b

    def div_rn(self, a, b):
        return a / b

    def neg(self, a):
        return -a

    def sqrt_rn(self, a):
        # The binary64 intermediate avoids approximate host vector roots.
        x = self.cast(self.cast(a, "f32"), "f64")
        return self.cast(self.cast(self.sqrt(x), "f32"), "f64")

    def sqrt(self, a):
        return _unary("sqrt", a)

    def max(self, a, b):
        if _scalars(a, b):  # numpy's: a NaN from either side, else the first maximal
            return a if a >= b or a != a else b  # noqa: PLR0124 (a NaN, uncoerced)
        if _numpy(a, b):
            return np.maximum(a, b)
        torch = _torch()
        if isinstance(b, (int, float)):
            return torch.clamp_min(a, b)
        if isinstance(a, (int, float)):
            return torch.clamp_min(b, a)
        return torch.maximum(a, b)

    def min(self, a, b):
        if _scalars(a, b):
            return a if a <= b or a != a else b  # noqa: PLR0124
        if _numpy(a, b):
            return np.minimum(a, b)
        torch = _torch()
        if isinstance(b, (int, float)):
            return torch.clamp_max(a, b)
        if isinstance(a, (int, float)):
            return torch.clamp_max(b, a)
        return torch.minimum(a, b)

    def rclamp(self, a, eps):
        return 1.0 / self.max(a, eps)

    def log(self, a):
        return _unary("log", a)

    def exp(self, a):
        return _unary("exp", a)

    def log1p(self, a):
        return _unary("log1p", a)

    def sin(self, a):
        return _unary("sin", a)

    def cos(self, a):
        return _unary("cos", a)

    def atan(self, a):
        return _unary("atan", a)

    def cube(self, a):
        if _scalars(a):
            try:
                return math.pow(a, 3.0)
            except OverflowError:
                return math.copysign(math.inf, a)
        if _numpy(a):
            return np.power(a, 3.0)
        torch = _torch()
        t = torch.as_tensor(a)
        # A tensor exponent uses pow rather than ATen's multiplication shortcut for a
        # scalar exponent.
        return torch.pow(t, torch.full_like(t, 3.0))

    def detach(self, a):
        return a.detach() if hasattr(a, "detach") else a

    def floor(self, a):
        return _unary("floor", a)

    def texel(self, handle, x, y, w, area, layout):
        table, rows = handle
        if isinstance(table, np.ndarray):

            def index(a):
                return np.asarray(a, dtype=np.int64)
        else:
            torch = _torch()

            def index(a):
                return torch.as_tensor(a, dtype=torch.long, device=table.device)

        pos = offset(*map(index, (x, y, w, area)), layout)
        return self.cast(table[rows, pos], "f64")

    bilinear = interpolate

    def lt(self, a, b):
        return a < b

    def le(self, a, b):
        return a <= b

    def gt(self, a, b):
        return a > b

    def ge(self, a, b):
        return a >= b

    def finite(self, a):
        if _scalars(a):
            return math.isfinite(a)
        if _numpy(a):
            return np.isfinite(a)
        return _torch().isfinite(a)

    def and_(self, a, b):
        if _scalars(a, b):
            return a and b
        if _numpy(a, b):
            return np.asarray(a) & np.asarray(b)
        torch = _torch()
        return torch.as_tensor(a) & torch.as_tensor(b)

    def or_(self, a, b):
        if _scalars(a, b):
            return a or b
        if _numpy(a, b):
            return np.asarray(a) | np.asarray(b)
        torch = _torch()
        return torch.as_tensor(a) | torch.as_tensor(b)

    def not_(self, a):
        if _scalars(a):
            return not a
        return ~a

    def where(self, c, a, b):
        if _scalars(c, a, b) or isinstance(c, bool):
            return a if c else b
        if _numpy(c, a, b):
            return np.where(c, a, b)
        torch = _torch()
        dt = next((x.dtype for x in (a, b) if torch.is_tensor(x)), torch.float64)
        bools = (True, False, torch.bool)  # (by identity: 1.0 == True)
        num = [x for x in (a, b) if all(getattr(x, "dtype", x) is not t for t in bools)]
        if len(num) < 2:  # a predicate beside a number is the number (torch.where)
            dt = getattr(num[0], "dtype", torch.float64) if num else torch.bool
        dev = next(x.device for x in (c, a, b) if torch.is_tensor(x))
        if getattr(c, "dtype", torch.bool) != torch.bool:  # a number: true where not 0
            c = c != 0
        a, b = (
            x.to(dt) if torch.is_tensor(x) else torch.full((), x, dtype=dt, device=dev)
            for x in (a, b)
        )
        return torch.where(c, a, b)

    def cast(self, a, dtype):
        if _scalars(a):
            return round_to(float(a), dtype)
        if _numpy(a):
            return a.astype(CAST_DTYPES[dtype])
        return a.to(getattr(_torch(), CAST_DTYPES[dtype]))

    def undist(self, px, py, k1, k2, ux, uy, component):
        return (ux, uy)[component]


EVAL = Eval()
