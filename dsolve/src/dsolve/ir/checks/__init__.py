# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The checks of a problem's declarations with their input data, over the normal form
(`normal`), inferred from structure and never from a name. `check(pb)`
checks the inputs of `pb` (`ir.check_input_data`, refused first) and refuses,
together:

- rows: no initial rows where a check reads them (an SE3 or bounded field); an SE3
  variable's row, or an SE3 datum's, whose R is no rotation to ROTATION_TOL; a row a
  transform expression reads (its chain's variables' and data's) that is not finite or
  not a rotation as given to SOURCE_INPUT_TOL (`geometry.poses`: the engine projects
  none); a transform expression that is no SE3 pose of SE3 rows ("not_built");
- bounds: on a component the type cannot bound; an initial value outside them;
- fields: an image size on a variable that is no camera, or not a (2,) data field over
  its space; an objective that asks for a camera's image size (its trace's inputs,
  `support.traced`) of a camera without one; a data field an evaluation of a factor
  reads (`support.data_reads`, an image size it asks for) with no value supplied; an
  objective's datum or
  anchor read from no data field of its declared per-row shape and floats; the
  objective's own refusals of its roles' types (`Objective.check_types`);
  a role that moves but whose step the residual never reads (`support.stepped`, the
  tangent contract); a weight term of a field that is not scalar, or of values not
  finite and >= 0 (-0.0 a zero); a held landmark ("not_built": the analysis reads
  every landmark free); a landmark component no residual reaches (the read closure,
  `support.reads`); no gauge; a gauge of no SE3 variable or of no rows;
- the gauge rule of chains (`rigs`).

`gauge_rank(J, gauge)` is the numeric diagnostic: the null space of a replica's
Jacobian beside the gauge's columns.
"""

from __future__ import annotations

import copy

import numpy as np

from dsolve.errors import Collector

from ..inputs import CheckedInputs, InitialRows, bad_weight, check_input_data, entry
from ..inputs import finite, read_rows, rows
from . import declarations as D
from .declarations import OUTER
from .gauge import gauge_rank, nullity, rigs


def check(pb, *, preference=None) -> CheckedInputs:
    """`pb` with its inputs checked (`ir.check_input_data`) and its declarations
    checked (module docstring); refused with every finding."""
    b, out = check_input_data(pb, preference=preference), Collector()
    D.fields(pb, b, out)
    chains = D.sources(pb, out)
    D.factors(pb, b, out)
    D.held(pb, b, out)
    rigs(pb, b, chains, out)
    out.raise_any()
    return b


class _Rows:
    """Rows a solve gives: their shape and dtype read in place, their values copied
    to the host at the first read alone (`host`). A dtype numpy does not name (a
    tensor's bfloat16) is `_Unnamed`: of no kind a rule admits, refused by its name."""

    def __init__(self, v):
        self.v, self.shape, self.host = v, tuple(v.shape), None
        name = str(v.dtype).removeprefix("torch.")
        try:
            self.dtype = np.dtype(name)
        except TypeError:  # numpy names no such type: refused by its name (`rows`)
            self.dtype = _Unnamed(name)

    def bad_weight(self, nonzero: bool) -> bool:
        """Whether any weight fails, reduced where the rows live (`bad_weight`)."""
        x = self.v if hasattr(self.v, "detach") else np.asarray(self)
        return bad_weight(x, self.dtype, nonzero)

    def __array__(self, dtype=None, copy=None):
        if self.host is None:
            self.host = read_rows(self.v)
        return np.asarray(self.host, dtype=dtype)


class _Unnamed(str):
    """A dtype by its name alone: of no kind (`rows` admits none)."""

    kind = "?"


def _given(node, slot: str, v):
    """A solve's rows: a tensor a pose or a box rule reads (an initial value, an SE3
    schema's datum) stays on its carrier, where each rule reduces it (`InitialRows`:
    the verdict read, the rows for a refusal); any other is read in place (`_Rows`),
    each as the owner's entry gives it (`ir.inputs.entry`: a list's host numbers)."""
    r = _Rows(v := entry(v))
    carried = slot == "init" or (slot == "value" and D._se3(node))
    return (
        InitialRows(v)
        if carried and hasattr(v, "detach") and r.dtype.kind != "?"
        else r
    )


def source(b, field, value, count, out, nonzero, checks, at):
    """A slice of a plain observation field. Defer verdicts to iterator exhaustion."""
    a = _Rows(value)
    if rows(b, field, "value", a, out, count=count) and nonzero is not None and count:
        from dsolve.errors import Refusal, Refused

        def refused(n):
            bound = "positive" if nonzero else "nonnegative"
            why = f"weights must be finite and {bound}"
            fix = "supply valid weight rows"
            return Refused([Refusal("data", at, "invalid weight", why, fix)])

        checks.append((bad_weight(value, a.dtype, nonzero, deferred=True), refused))


def replaced(pb, b, given: dict, out, placed=None, held=None) -> dict:
    """Rows a solve gives in place of `pb`'s, {(field, slot): rows} (`b`: `pb` checked),
    admitted by the rules that admitted their declaration at `check`, on their fields
    alone: their shape and kind (`ir.inputs.rows`, a datum's dtype also the one its
    plan places it at, {field: dtype name} `placed`, or any float one where the
    datum's are floats: the load casts them, but none wider than the dtype its plan
    holds them in as given, {field: dtype name} `held`), an initial value's finiteness
    (`ir.inputs.finite`), then the rules above that read rows; refused into `out`.
    -> {(field, slot): the host rows a rule read}."""
    mine, given = Collector(), {k: _given(*k, v) for k, v in given.items()}
    at, kept = placed or {}, held or {}
    for (node, slot), x in given.items():
        if rows(b, node, slot, x, mine, at.get(node), cast=True, held=kept.get(node)):
            finite(node, slot, x, mine)
    if not mine:
        trial, only = copy.copy(pb), {f for f, _ in given}
        trial.input_data = {**pb.input_data, **given}
        D.fields(trial, b, mine, only)
        D.sources(trial, mine, only)
        D.factors(trial, b, mine, only)
    out.extend(mine.refusals)
    return {
        k: x.host
        for k, x in given.items()
        if isinstance(x, _Rows) and x.host is not None
    }


__all__ = ["OUTER", "check", "gauge_rank", "nullity", "replaced", "rigs"]
