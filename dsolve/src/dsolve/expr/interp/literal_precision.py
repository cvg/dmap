# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A float literal in printed Triton: how Triton types it, and how dsolve prints one so
its value survives. The one home of the literal-precision policy; every site below
imports it from here.

Triton (3.8) types a float literal fp32 when it is a nonzero finite value in fp32's
normal range (`semantic.to_tensor`; outside that range, fp64) and rounds it to fp32
wherever it converts the literal on its own, even against an fp64 operand (1e-12 ->
9.99999996e-13): an operand of tl.maximum / tl.minimum, of a comparison and of
tl.clamp, a masked load's fill, a stored value, a float constexpr or scalar parameter,
and a tl.where between two literals (fp32 whatever reads it). Arithmetic keeps the
literal exact, and so does a tl.where value operand beside a tensor one. The policy:

    fp32_inexact(v)       the one test: a literal Triton types fp32 that fp32 does not
                          represent (`fp32_exact(v)`: fp32 represents v)
    weak typing           a kernel-IR literal is weak: it adopts its operand's
                          precision (`compiler.kernel.ir`'s const rule,
                          `compiler.kernel.build._infer`); a product of literals is weak only
                          where fp32 computes it exactly (`build._weak_values`)
    literal_operands      typed precision decisions (`compiler.kernel.passes`): a clamp or
                          comparison literal adopts its peer's precision; a select
                          between literals adopts its readers' precision. The printer
                          spells those decisions as explicitly typed tiles.
    stores                a literal a kernel-IR Store writes or accumulates is printed
                          at its fp64 destination's precision (`printer._emit_Store`)
    the guard             the sites the printers do not rewrite, found on the printed
                          text (`compiler.kernel.literals`): the printer refuses a kernel
                          that holds one where the operand is fp64
    the templates         a constant a kernel would round is not printed: an fp64
                          input or a runtime fill
"""

from __future__ import annotations

import math
import re

from .eval import round_to

#: fp32's smallest normal and largest finite magnitudes
F32_MIN, F32_MAX = 2.0**-126, (2.0 - 2.0**-23) * 2.0**127
#: a float literal's token inside a printed statement
FLOAT_TOKEN = re.compile(
    r"(?<![\w.])(\d+\.\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)"
)


def fp32_exact(v: float) -> bool:
    """fp32 represents the float `v` exactly (zero and fp32's subnormals included):
    finite, within fp32's range, and rounding to fp32 leaves it unchanged."""
    return math.isfinite(v) and abs(v) <= F32_MAX and round_to(v, "f32") == v


def fp32_inexact(v) -> bool:
    """A float literal Triton types fp32 (nonzero, finite, fp32's normal range) that
    fp32 does not represent."""
    return (
        not isinstance(v, bool)
        and isinstance(v, float)
        and F32_MIN <= abs(v) <= F32_MAX
        and not fp32_exact(v)
    )


__all__ = [
    "F32_MAX",
    "F32_MIN",
    "FLOAT_TOKEN",
    "fp32_exact",
    "fp32_inexact",
]
