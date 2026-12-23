# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A plan's menus decided at prepare and what it records of them, and the plan as text
for its readers (a tool, a learning loop, a person).

    decide(plan, env, arch) -> (each region's nodes by rate as prepare keeps them,
    Receipt)
                    (a region's entry under `nodes.ENTRY` and its search under
                    `nodes.SEARCH`, where it has one)
    Receipt(key, decisions, runs, sized)    (`text()`: it in a line)
    explain(plan)   the plan as text: its key, each refusal, each region's nodes by
                    their rate (a menu: its rule's thresholds, each alternative's nodes)
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .nodes import ENTRY, SEARCH, Menu
from ...ir.nodes import where


@dataclass(frozen=True)
class Receipt:
    """What prepare decided of the plan `key`: each menu's `Decision`, in the order
    prepare meets the menus (a region's rates in order, a menu before those of the
    alternative it keeps); `runs`: where prepare covered the nodes (`cover`), each run
    in order, (its rate, its name, its implementation's). A manifest of what prepare
    PLANNED for every region, a phase of no iteration's too: what a solve ran is its
    route's record (the stages that prepared it, its launches), not this. `sized`: per
    class of the eliminating run's batch, the `Decision`s of what its implementation
    decides of the class by a count (`implementations.Cost.rules`). No alternative of
    the plan's nodes hangs on one, so a replayed receipt replays none: every prepare
    decides them. `order`: the word of the plan's order (`Schedule.eliminate`, where
    it nested a field in rows), else None: a schedule at the default order replays it
    (`Schedule.replay`). `reduced` records the chosen storage for an auto replay.
    `ladder`: each storage prepare tried after the one asked was refused by capacity,
    the last the one taken (`runtime.prepared.Prepared._climb`)."""

    key: str
    decisions: tuple
    runs: tuple = ()
    sized: tuple = ()
    placements: tuple = ()
    mappings: tuple = ()
    order: str | None = None
    reduced: object = None
    ladder: tuple = ()
    workspace_bytes: int | None = None

    def text(self) -> str:
        """The receipt in a line: the menus' decisions and the runs counted, the
        order, then each rule of `sized` with its thresholds and, per alternative
        kept, the classes' counts it was kept at."""
        by = {}
        for d in (d for ds in self.sized for d in ds):
            at = by.setdefault((d.rule, d.thresholds), {})
            at.setdefault(d.index, set()).add(d.count)
        sized = "".join(
            f"; {rule} against {thresholds}: "
            + ", ".join(f"{i} at {sorted(at[i])}" for i in sorted(at))
            for (rule, thresholds), at in by.items()
        )
        choices = "".join(
            f"; {d.rule} at {d.count} against {d.thresholds}: {d.index}"
            for d in self.decisions
        )
        places = "".join(f", {where(f)}: {p.value}" for f, p in self.placements)
        arms = "".join(
            f", arm {arm}, narrowed {narrow}" for _, arm, narrow in self.mappings
        )
        steps = "".join(f"; storage ladder: {s}" for s in self.ladder)
        return (
            f"{len(self.decisions)} decisions, {len(self.runs)} runs, order "
            f"{self.order!r}{choices}{sized}{places}{arms}{steps}"
        )


def _keep(nodes: tuple, env, arch: str, left, done: dict, made: list) -> list:
    """`nodes` as prepare keeps them, each menu the alternative decided: `decide`'s
    state passed in (the replayed decisions `left`, the menus `done`, the decisions
    `made`), so that no cell names this function and holds the checked problem past its
    return."""
    out, state = [], (env, arch, left, done, made)
    for n in nodes:
        if not isinstance(n, Menu):
            for count, most, no in getattr(getattr(n, "form", None), "chosen", ()):
                if (at := count.at(env)) > most:
                    raise ValueError(str(replace(no, reason=no.reason.format(at))))
            out.append(n)
            continue
        if n in done:  # (an entry's: the phase before's menu, as decided)
            out += _keep(n.alternatives[done[n]], *state)
            continue
        d = None if left is None else left and left.pop(0)
        fits = d and d.rule == n.rule.name and 0 <= d.index < len(n.alternatives)
        if not (fits or left is None):
            raise ValueError(
                f"the replayed decision {d or None} is none of the menu "
                f"{n.rule.name!r} of {len(n.alternatives)} alternatives"
            )
        d = n.rule.choose(env, arch, d)
        made.append(d)
        done[n] = d.index
        out += _keep(n.alternatives[d.index], *state)
    return out


def decide(plan, env, arch: str) -> tuple:
    """(each region's {rate: its nodes, of each menu the alternative decided}, the
    `Receipt`). A menu is decided by its rule over `env`'s counts on `arch`, or as the
    receipt the schedule replays says. An alternative the schedule chose in a rule's
    place (a keyed form's `chosen`) is checked like a decided one: where it does
    not hold at the problem's count it is refused, as a `Refusal` reads (what was
    chosen, why with the count, the change)."""
    replays, made = plan.schedule.replays, []
    if replays is not None and replays.key != plan.key:
        raise ValueError(f"a receipt of the plan {replays.key} replays on {plan.key}")
    left, done = None if replays is None else list(replays.decisions), {}
    state, regions = (env, arch, left, done, made), plan.graph.regions
    kept = [{rate: _keep(ns, *state) for rate, ns in r.at.items()} for r in regions]
    for k, r in zip(kept, regions):
        k.update({ENTRY: _keep(r.entry, *state)} if r.entry else {})
        k.update({SEARCH: _keep(r.search, *state)} if r.search else {})
    if left:
        raise ValueError(f"{len(left)} replayed decisions past the plan's menus")
    order = plan.schedule.eliminate  # (`lower`: a word that nests none reads None)
    order = order if isinstance(order, str) else None
    return kept, Receipt(
        plan.key,
        tuple(made),
        placements=plan.placements,
        order=order,
        reduced=plan.schedule.storage.reduced,
        workspace_bytes=plan.schedule.storage.workspace_bytes,
    )


def _lines(nodes: tuple, pad: str) -> list:
    out = []
    for n in nodes:
        if not isinstance(n, Menu):
            out.append(pad + type(n).__name__)
            continue
        out.append(f"{pad}menu {n.rule.name}, its count against {n.rule.rows()}:")
        for i, alt in enumerate(n.alternatives):
            out += [f"{pad}  alternative {i}:", *_lines(alt, pad + "    ")]
    return out


def explain(plan) -> str:
    state = "complete" if plan.complete else f"refused ({len(plan.refused)})"
    lines = [f"plan {plan.key}: {state}"]
    lines += [f"  refused: {r}" for r in plan.refused]
    lines += [f"  {where(f)}: {p.value}" for f, p in plan.placements]
    for r in () if plan.graph is None else plan.graph.regions:
        phase = "the solve" if r.phase is None else f"phase {r.phase}"
        if r.entry:
            lines += [f"  {phase}, at its entry:", *_lines(r.entry, "    ")]
        for rate, nodes in r.at.items():
            lines += [f"  {phase}, every {rate.value}:", *_lines(nodes, "    ")]
        if r.search:
            lines += [f"  {phase}, every sample:", *_lines(r.search, "    ")]
    return "\n".join(lines)
