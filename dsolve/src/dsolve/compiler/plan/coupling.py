# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""What a factor over a join couples its landmark to, read from its column-block table
(`ir.analysis.column_table`) as the keyed lowering's rules read it (`Coupling`). It
reads structure only.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...ir import types
from ...ir.analysis import ColumnTable, column_table
from ...ir.nodes import Factor, Join, Var

#: what a factor's lane factors add to its landmark's eliminate: nothing (None: no
#: lane factor), in-lane terms with at most one block of at most one column at the key
#: ("terms": a depth prior and its scale), or retained blocks with a direct Gram of
#: their own ("blocks")
LANES = (None, "terms", "blocks")


@dataclass(frozen=True)
class Coupling:
    """What a factor over a join couples its landmark to (`coupling`): `host` whether
    it reads a block at the key's slot; `own` the widest block a slot reads at its own
    row (its columns; 0: none); `placed` the one field its slots read through a map
    (None: none, or several) and `columns` its tangent; `lane` of `LANES`."""

    host: bool
    own: int
    placed: Var | None
    columns: int
    lane: str | None


def table(pb, factor: Factor, eliminated: tuple) -> ColumnTable | None:
    """The column-block table including derived values. None off a join."""
    if not isinstance(factor.space, Join):
        return None
    return column_table(pb, factor, eliminated)


def coupling(table: ColumnTable) -> Coupling:
    """The `Coupling` of a factor over a join, from its column-block table."""
    key, blocks = table.slots[0], [b for s in table.slots for b in s.blocks]
    placed = list(dict.fromkeys(b.field for b in blocks if b.tables))
    one = placed[0] if len(placed) == 1 else None
    terms = len(table.lanes) == 1 and len(table.lanes[0].blocks) <= 1
    terms = terms and all(
        b.slot == key.path and not b.tables and b.columns <= 1
        for b in table.lanes[0].blocks
    )
    return Coupling(
        bool(key.blocks),
        max((b.columns for b in blocks if not b.tables), default=0),
        one,
        0 if one is None else types.tangent(one.type),
        LANES[bool(table.lanes) + (bool(table.lanes) and not terms)],
    )
