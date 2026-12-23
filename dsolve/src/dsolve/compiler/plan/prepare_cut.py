# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Physical cut tables and their pinned storage costs at prepare."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ...errors import Refusal, Refused
from ...ir import types
from ...ir.nodes import Var
from .cut import prepare_tables
from .keyed import batch
from .nodes import Map, Rate
from .schedule import DerivedPlacement


def refuse(what, why):
    raise Refused(
        [Refusal("not_built", "a derived cut", what, why, "solve with device='cpu'")]
    )


def placements(plan):
    """Name unsupported GPU placements before attempting a device cover."""
    if sum(p is DerivedPlacement.CUT for _, p in plan.placements) > 1:
        refuse("several derived cuts", "one pinned cut serves the elimination")
    for field, place in plan.placements:
        if place is DerivedPlacement.CUT:
            continue
        what = f"derived placement {place.name} on the GPU"
        if (
            field not in dict(plan.schedule.derived)
            and place is DerivedPlacement.SOURCE
        ):
            what = (
                "a derived field with no alias, including a derived field "
                "that is not a chain"
            )
        refuse(what, "the pinned GPU implementation requires an aliased CUT")


def check(nodes):
    """Require an aliased cut for every mapped block before covering GPU nodes."""
    maps = [n for n in nodes if isinstance(n, Map)]
    for n in maps:
        if n.placement is not DerivedPlacement.CUT:
            refuse(
                f"derived placement {n.placement.name} on the GPU", "only CUT is pinned"
            )
        if len(n.maps) != 1 or n.maps[0].port.alias is None:
            refuse(
                "a derived field with no alias",
                "the pinned cut reads one relative alias",
            )
    return maps


@dataclass(frozen=True)
class PreparedCut:
    boundary: object
    checked_inputs: object
    tables: object
    kept: object
    map_bytes: tuple
    columns: dict
    arm: str
    narrow: bool


def prepare(env, regions, lay):
    """Prepare one cut to physical columns, retaining the edge order of its
    incidence."""
    maps = check(regions[0][Rate.STEP])
    if not maps:
        return None
    if len(maps) != 1:
        refuse("several derived cuts", "one pinned cut serves the elimination")
    b = maps[0].maps[0].port
    alias, checked_inputs = b.alias, env.checked_inputs
    columns, first = {}, 0
    for f in env.pb.of(Var):
        columns[f] = first
        first += env.size(f.space) * types.tangent(f.type)
    j = alias.factor.space
    hosts = checked_inputs.resolve(j.on[0][0])
    kept = np.flatnonzero(np.isin(hosts, lay.set))
    size = len(hosts)
    tables = prepare_tables(
        checked_inputs,
        alias,
        columns=columns,
        kept=kept,
        slots=kept,
        size=size,
        own=True,
    )
    if any(not alias.kinds[c.code] for c in tables.classes):
        refuse("an identity cut", "an edge within one source row has no relative pose")
    sizes = []
    for cls in lay.classes:
        slots = [np.flatnonzero(hosts == s) for s in cls.sets]
        if len({len(s) for s in slots}) != 1:
            refuse(
                "a cut chunk the pinned implementation cannot take",
                "unequal edge slots",
            )
        c = tables.chunk(np.asarray(slots), np.zeros(len(slots), np.int64))
        V, _, Pw = c.shape
        sizes.append(8 * (V + 1) * Pw * b.width**2)
    return PreparedCut(
        b,
        checked_inputs,
        tables,
        kept,
        tuple(sizes),
        columns,
        maps[0].arm,
        maps[0].narrow,
    )


def costs(cut, costs):
    """The cut's dense map is alive beside each chunk's products."""
    if cut is None:
        return costs
    return [
        replace(c, temporary=(*c.temporary, n)) for c, n in zip(costs, cut.map_bytes)
    ]


def physical(env, form):
    """The source-column layout of the mapped reads, including held provenance."""
    return env.layout(batch(replace(form, mapped=())))


def mappings(cut):
    return () if cut is None else ((cut.boundary.derived, cut.arm, cut.narrow),)
