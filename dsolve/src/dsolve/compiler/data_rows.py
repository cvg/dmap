# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Carrier-preserving tensor reads and checks of stored and computed data."""

from __future__ import annotations

import numpy as np
import torch

from dsolve.expr import evaluate
from dsolve.ir.inputs import InitialRows
from dsolve.ir.nodes import Data, traced, native as physical


def resolve(checks, counts=()):
    """Read device verdicts in one host sync. Raise the first failure in input
    order or return the sum of any accompanying counts."""
    values = [x.reshape(()).long() for x in [*(b for b, _ in checks), *counts]]
    values = torch.stack(values).tolist() if values else []
    for n, (_, refusal) in zip(values, checks):
        if n:
            raise refusal(n)
    return sum(values[len(checks) :])


def selected(checked, at, rows, replacements=None, device=None):
    """Gather each leaf on its carrier and evaluate the selected result rows."""
    f = at.field
    indices = checked.take(at.path, rows)
    if isinstance(f, Data):
        values = replacements or {}
        if f in values or f.label in values:
            value = values[f] if f in values else values[f.label]
        else:
            value = checked.pb.input_data[f, "value"]
        value = value.value if isinstance(value, InitialRows) else value
        if torch.is_tensor(value):
            idx = torch.as_tensor(indices, dtype=torch.int64, device=value.device)
            return value[idx].to(device=device)
        subset = np.asarray(value)[indices]
        native = subset.astype(subset.dtype.newbyteorder("="), copy=False)
        return torch.as_tensor(native, device=device)
    trace, env = traced(f), {}
    for a, symbols in zip(f.inputs, trace.ins):
        x = selected(checked, a, indices, replacements, device)
        if physical(a.field):
            x = x.double()
        device = x.device
        cols = x.reshape(len(indices), len(symbols.value)).unbind(1)
        env.update((v.val, col) for v, col in zip(symbols.value, cols))
    dtype = getattr(torch, f.schema.dtype or "float64")
    cols = [
        torch.as_tensor(v, dtype=dtype, device=device).expand(len(rows))
        for v in evaluate(trace.rows, env)
    ]
    return torch.stack(cols, dim=1).reshape(len(rows), *f.schema.shape)


def chunks(checked, field, replacements=None, limit=65536):
    """Yield (start, result) with bounded gather and expression temporaries."""
    n = checked.size(field.space)
    for start in range(0, max(n, 1), limit):
        rows = np.arange(start, min(start + limit, n))
        yield start, selected(checked, field @ field.space, rows, replacements)
