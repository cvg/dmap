# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The card table as the generator reads it (`card_rows`: the measurements).

    stack()                    this process's compiler stack: (torch, Triton), each
                               major.minor
    serving(arch, stack)       the stack whose rows serve this one
    find(arch, stack, shape)   the class's row on that architecture and the stack that
                               serves this one, or None: a row of another architecture
                               never applies, nor a row of phase or fold facts
    card(choices, arch, stack) -> (choices, source)
                               the unset card choices of `launch.shape` from its row;
                               `source` is what EXPLAIN says of them: the row's key, or
                               that no row was measured there and the class keeps the
                               general values (None: no shape class)
    scoped(choices, arch, stack, facts) -> (numbers, source)
                               choices measured within the given structural bounds
    fold(choices, arch, stack, facts) -> (numbers, source)
                               the card numbers of a factor's fold of `facts`
                               ({fact: value}): those of the class's rows whose facts
                               hold on it, under the hints. One choice a fold has one
                               measurement
    placed(choices, arch, stack, views) -> (choices, source) or None
                               the generated fold's bucket of `views` views: the
                               record under its rows of that view count, None where
                               none was measured (the general placement)
    recorded(choices, shape)   `choices` with the class's recorded defaults under the
                               caller's hints, with `launch.shape` fixed to the class
    measured(shape)            the record the class's rows were measured on, before its
                               recorded defaults (`card_rows.MEASURED_ON`)
    version(shape, texts)      the class's version: a digest of what its kernels are,
                               its recorded card rows and defaults, the reference rows
                               of its kernels' texts (`texts`) and its `REVISION`. A
                               commit that changes none of them keeps the version, so
                               a record row that names it stays valid

A hint is never replaced: a card number or a recorded default fills a choice the caller
did not set, whatever value the caller gave.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from . import card_rows
from .choices import Choices, OperationPrecision, declared, refuse

#: the choices a card row may hold (and the back-substitution's row form, a form's
#: field)
CARD_CHOICES = frozenset(name for name, *_, card in declared() if card) | {"form.row"}


def stack() -> tuple:
    import torch
    import triton

    return tuple(".".join(m.__version__.split(".")[:2]) for m in (torch, triton))


def versions() -> tuple:
    """torch's and Triton's whole versions, as plain strings (a class store's key,
    `runtime.compiled_class`: a patch release of either is another store)."""
    import torch
    import triton

    return tuple(str(m.__version__) for m in (torch, triton))


def _class(shape: str, defaults) -> tuple:
    if shape not in defaults:
        why = f"no shape class: one of {sorted(defaults)}"
        refuse("launch.shape", shape, why, "name a recorded shape class")
    return defaults[shape]


def serving(arch: str, stack: tuple, rows=None) -> tuple:
    """The stack whose rows a process on `stack` runs with: its own where the table has
    one for `arch`, else the reference stack. The general values are no safe default on
    another stack: on torch 2.13 with Triton 3.7 the class Schur of 75 photos took 70
    times as long with them (RTX 5090, 2026-12-22)."""
    rows, mine = card_rows.ROWS if rows is None else rows, tuple(stack)
    own = any((r.arch, tuple(r.stack)) == (arch, mine) for r in rows)
    return mine if own else card_rows.STACK


def find(arch: str, stack: tuple, shape: str, rows=None):
    rows = card_rows.ROWS if rows is None else rows
    key = (arch, serving(arch, stack, rows), shape)
    got = [r for r in rows if (r.arch, tuple(r.stack), r.shape) == key and not r.where]
    if len(got) > 1:
        raise ValueError(f"{len(got)} card rows of {key}: one measurement a key")
    return got[0] if got else None


def card(choices: Choices, arch: str, stack: tuple, rows=None) -> tuple:
    """The unset card choices of `launch.shape` from the measured table: (choices,
    source)."""
    key = (arch, serving(arch, stack, rows), choices.launch.shape)
    row = find(*key, rows) if choices.launch.shape else None
    honoured(choices, row.numbers if row else {})
    if not choices.launch.shape:
        return choices, None
    if row is None:
        key = (arch, tuple(stack), choices.launch.shape)
        return choices, f"no measured card numbers for {key}: the general values"
    other = "" if key[1] == tuple(stack) else f", for {tuple(stack)}"
    return choices.having(
        {k: v for k, v in row.numbers.items() if k not in choices.hints}
    ), f"card numbers of {key}{other}"


def fold(choices, arch, stack, facts, rows=None, *, phase=None):
    return scoped(choices, arch, stack, facts, rows, at_fold=True, enclosing=phase)


def scoped(choices, arch, stack, facts, rows=None, *, at_fold=False, enclosing=None):
    """Match at least one local fact and all bounds, including enclosing phase facts."""
    bounds = facts if enclosing is None else enclosing | facts
    rows = card_rows.ROWS if rows is None else rows
    key = (arch, serving(arch, stack, rows), choices.launch.shape)
    numbers, source = {}, []
    for r in rows:
        if (r.arch, tuple(r.stack), r.shape) != key or not r.where:
            continue
        if not any(f in facts for f, _, _ in r.where):
            continue
        if all(
            f in bounds
            and (lo is None or bounds[f] >= lo)
            and (hi is None or bounds[f] <= hi)
            for f, lo, hi in r.where
        ):
            if set(numbers) & set(r.numbers):
                both = sorted(set(numbers) & set(r.numbers))
                why = f"two card rows of {key} set {both} at {facts}"
                raise ValueError(f"{why}: one measurement a choice")
            numbers |= r.numbers
            source.append(str(r.where))
    honoured(choices, numbers, fold=at_fold)
    mine = {k: v for k, v in numbers.items() if k not in choices.hints}
    return mine, f"card numbers of {key} where {' and '.join(source)}" if mine else None


def placed(choices, arch, stack, views, rows=None):
    """The card's bucket of `views` views of the generated fold (`setup.placed_ranges`):
    (the record with its rows' numbers under the hints, their source), or None where no
    row of the class measured that view count there (and of a bucket of no view
    count, `views` <= 0: `setup.placed_ranges`'s unkeyed)."""
    if views <= 0:
        return None
    bare = replace(choices, hints=frozenset())
    numbers, source = scoped(bare, arch, stack, {"views": views}, rows, at_fold=True)
    if not numbers:
        return None
    mine = {k: v for k, v in numbers.items() if k not in choices.hints}
    return choices.having(mine), source


def pivot_values(choices, key, names, facts=None):
    """Launch values across a card's pivot intervals, holding the fold facts fixed."""
    arch, stack, rows = key
    rows = card_rows.ROWS if rows is None else rows
    key = (arch, serving(arch, stack, rows), choices.launch.shape)
    points = set()
    for r in rows:
        if (r.arch, tuple(r.stack), r.shape) != key:
            continue
        if set(names).intersection(r.numbers):
            for fact, lo, hi in r.where:
                if fact == "pivot_rows":
                    points.update((0, lo or 0))
                    if hi is not None:
                        points.add(hi + 1)
    values = {}
    for n in sorted(points):
        phase = {"pivot_rows": n}
        numbers, _ = scoped(
            choices,
            arch,
            stack,
            phase if facts is None else facts,
            rows,
            at_fold=facts is not None,
            enclosing=phase,
        )
        view = choices.having(numbers)
        values[tuple(view.get(k) for k in names)] = None
    return tuple(values)


def honoured(choices: Choices, numbers, fold=False) -> None:
    """The row form set where no kernel reads it by a card row (`numbers`) or a hint,
    refused: a fold's row, a class whose back-substitution is not the stored route's
    (`ragged.FORM`)."""
    reads = not fold and choices.form.ragged
    if "form.row" in set(numbers) | (set() if fold else choices.hints) and not reads:
        why = "no back-substitution there reads it: the stored route's does"
        row = numbers["form.row"] if "form.row" in numbers else choices.form.row
        refuse("form.row", row, why, "drop it")


def recorded(choices: Choices, shape: str, defaults=None) -> Choices:
    """`choices` with the recorded defaults of a shape class under the caller's
    hints."""
    mine = _class(shape, card_rows.RECORDED if defaults is None else defaults)
    field = "launch.shape"
    if field in choices.hints:
        if choices.launch.shape != shape:
            refuse(
                field,
                choices.launch.shape,
                f"the registered class is {shape!r}",
                f"drop the hint or use {shape!r}",
            )
        choices = replace(choices, hints=choices.hints - {field})
    values = {k: v for k, v in mine.items() if k not in choices.hints}
    return choices.having(values | {field: shape})


def measured(shape: str) -> Choices:
    values, operations = _class(shape, card_rows.MEASURED_ON)
    ops = []
    for name, types in operations:
        kept = {k: v for k, v in types.items() if k != "stored"}
        stored = tuple((n, "f32") for n in types["stored"].split())
        ops.append((name, OperationPrecision(stored, **kept)))
    return Choices(operations=tuple(ops)).having(values)


#: per class, an integer its writer raises when the class's behaviour changes with its
#: text-matrix rows and card rows equal (a launch's order or grid, a table's content,
#: host code): a version is a digest of the three
REVISION = {"dense1": 7, "dense1p": 7, "ragged1": 7, "wide1": 5}


def version(shape: str, texts=(), rows=None, defaults=None, revision=None) -> str:
    rows = card_rows.ROWS if rows is None else rows
    mine = _class(shape, card_rows.RECORDED if defaults is None else defaults)
    revision = REVISION[shape] if revision is None else revision
    numbers = sorted(
        (r.arch, list(r.stack), sorted(r.numbers.items()))
        + ((list(r.where),) if r.where else ())
        for r in rows
        if r.shape == shape
    )
    what = [shape, revision, sorted(mine.items()), numbers, sorted(map(list, texts))]
    return hashlib.sha256(json.dumps(what).encode()).hexdigest()[:12]


__all__ = ["CARD_CHOICES", "REVISION", "card", "find", "fold", "measured", "recorded"]
__all__ += ["pivot_values", "placed", "scoped", "serving", "stack", "version"]
