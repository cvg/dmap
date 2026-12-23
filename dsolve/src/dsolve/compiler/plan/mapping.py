# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Cut implementation menus with configurable count thresholds."""

from __future__ import annotations

from dataclasses import replace

from .prepare_cut import refuse
from .nodes import Count, Menu, Rule
from .schedule import DerivedPlacement

#: Compact cut products win on the two measured architectures, from the first edge.
THETA_CUT_ARM = (("sm_89", (0,)), ("sm_120", (0,)))
THETA_CUT_NARROW = (("sm_89", (0,)), ("sm_120", (0,)))


def menu(node, schedule):
    """One edge count per choice, with atomic arms filtered before the rule."""
    if node.placement is not DerivedPlacement.CUT:
        return (node,)
    arms = ("dense",) if schedule.execution.ordered else ("dense", "compact")
    asked = schedule.mapping
    if asked != "auto":
        if asked not in arms:
            refuse(
                f"mapping arm {asked}", "only dense and unordered compact are pinned"
            )
        arms = (asked,)
    count = Count("size", (node.maps[0].port.field.space,))

    def narrow(arm):
        both = tuple((replace(node, arm=arm, narrow=n),) for n in (False, True))
        if schedule.narrow_mapping is not None:
            return both[bool(schedule.narrow_mapping)]
        if arm == "dense":
            return both[0]
        rule = Rule("cut_narrow", count, thresholds=THETA_CUT_NARROW)
        return (Menu(rule, both),)

    alts = tuple(narrow(arm) for arm in arms)
    if len(alts) == 1:
        return alts[0]
    rule = Rule("cut_arm", count, thresholds=THETA_CUT_ARM)
    return (Menu(rule, alts),)
