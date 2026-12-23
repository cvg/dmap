# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The settled choices of one prepared implementation, and why each is as it is.

    Policy(choices, arch, stack=None, rows=None)
        settles at once, before anything is allocated or compiled: the unset card
        numbers of the shape class on this architecture and compiler stack
        (`cards.card`), then the rules between choices (`applicable`), then the
        rules between sections on the settled record and on each fold's (`admit`)
        choices     the settled record
        notes       {choice: why it is not as asked}
        folds       {a factor's label: {choice: (value, source)}}: what a fold runs
                    with over the record (`fold`)
    decide, resolve, seal, phase, fold, explain, lines, specializations: below

A policy holds no tensor and reads no device: settling allocates nothing.
"""

from __future__ import annotations

from dataclasses import replace

from ...errors import Refusal, Refused
from dsolve.compiler.kernel.backend import get_backend
from . import applicable as A
from . import cards
from .choices import RECORDS, UNTYPED, Choices, OperationPrecision, declared, refuse
from .compiled import FUSED


PLAIN = OperationPrecision()
#: the blocks a launch of implicit warps (`launch.warps` 0 or None) runs a warp per 32
#: lanes of, and their value when unset (`compiled.Compiled`)
BLOCKS = {"fold.block": None, "fold.observation_block": None}
BLOCKS |= {"launch.retract_block": 128}


def admit(opt):
    """The rules between sections, on a settled record and on each factor's fold's
    (every record a kernel reads): a value of a section alone is its domain's
    (`choices.Domain`)."""
    for name, unset in () if opt.launch.warps else BLOCKS.items():
        lanes = opt.get(name) or unset or opt.fold.block
        if lanes > 1024:
            hinted = name not in opt.hints and "launch.warps" in opt.hints
            named = "launch.warps" if hinted else name
            why = f"{lanes} lanes a program, a warp per 32 (launch.warps "
            why += f"{opt.launch.warps}), pass CUDA's 1024 threads a block"
            refuse(named, opt.get(named), why, "set at most 1024 lanes or the warps")
    return opt


class Policy:
    def __init__(self, choices: Choices, arch: str, stack=None, rows=None):
        self.notes, self.sealed, self.folds = {}, frozenset(), {}
        stack = cards.stack() if stack is None else stack
        self.key = (arch, stack, rows)
        self.pivot_rows = None
        self.choices, source = cards.card(choices, arch, stack, rows)
        if (t := self.choices.get("launch.target")) and arch != "cpu":
            get_backend().target(t, arch)  # (checked on the device: `Backend.target`)
        ops = self.choices.operations
        unread = sorted(n for n, op in ops if op.fusion is not None and n not in FUSED)
        if unread:
            why = f"no generated kernel reads their fusion (they read {sorted(FUSED)})"
            how = (
                "set the fusion of the operation its kernels read (a fold's: linearize)"
            )
            refuse("operations", unread, why, how)
        typed = [n for n, op in ops if n in UNTYPED]
        typed = [n for n in typed if replace(dict(ops)[n], fusion=None) != PLAIN]
        if typed:
            why = "their kernels read their fusion alone (they run in fp64)"
            how = "set the stop's types on stop_eliminated and stop_retained"
            refuse("operations", sorted(typed), why, how)
        if source:
            self.notes["launch.shape"] = source
        opt = self.cascade()
        if opt.fold.inputs32:
            opt = self.decide(
                "fold.inputs32",
                A.inputs32(opt.observation_dtype, opt.precision_boundaries is not None),
            )

    def drop(self, opt, name, reason, general=None):
        if name in opt.hints:
            refuse(name, opt.get(name), f"the hint does not apply: {reason}")
        # (a record is settled before anything is allocated: a later elimination cannot
        # take it from an earlier one)
        if name in self.sealed:
            why = (
                f"{name} falls back after an elimination was prepared with "
                f"its record ({reason}): one settled record a prepared plan"
            )
            change = "set the choice as a hint, or prepare the eliminations apart"
            raise Refused(
                [Refusal("not_built", name, repr(opt.get(name)), why, change)]
            )
        self.notes[name] = "default, not applied: " + reason
        return opt.having({name: opt.general(name) if general is None else general})

    def cascade(self):
        opt, before = self.choices, None
        # (to a fixed point: a choice dropped late in the table can unmeet an earlier
        # one)
        while opt is not before:
            before = opt
            for name in A.RULED:
                reason = A.unmet(opt, name) if A.active(opt, name) else None
                if reason:
                    opt = self.drop(opt, name, reason)
            # (a choice of a specialization record the plan has not)
            for name, reason in A.foreign(opt):
                if A.active(opt, name):
                    opt = self.drop(opt, name, reason)
        # (every record the policy settles, and so every one a consumer reads)
        self.choices, self.form = admit(opt), opt.form
        return opt

    def decide(self, name, reason, general=None):
        """The answer of an applicability test for an active choice: a hint that does
        not apply is refused, a default falls back to its general form, and so does
        every choice that needs it."""
        if reason is None:
            return self.choices
        self.choices = self.drop(self.choices, name, reason, general)
        return self.cascade()

    def phase(self, pivot_rows):
        """Apply the measured card numbers for the phase's largest pivot field."""
        arch, stack, rows = self.key
        self.pivot_rows, self.phase_base = pivot_rows, self.choices
        numbers, source = cards.scoped(
            self.choices, arch, stack, {"pivot_rows": pivot_rows}, rows
        )
        if numbers:
            self.resolve(numbers, source)

    def fold(self, label, facts, tests) -> dict:
        """What a factor's fold of `facts` runs with over the settled record: the card
        numbers of its facts (`cards.fold`), and the general value of a choice that
        does not apply there (`tests`: {choice: why, None, or a function of the fold's
        record to either}) or whose needs are then unmet, the record's own included:
        {choice: value}. EXPLAIN says each."""
        numbers, source = cards.fold(
            self.choices,
            self.key[0],
            self.key[1],
            facts,
            self.key[2],
            phase={"pivot_rows": self.pivot_rows}
            if self.pivot_rows is not None
            else None,
        )
        mine, out = {}, dict(numbers)
        asked = set(numbers) | set(tests)
        asked |= {n for n, needs in A.NEEDS.items() if {m for m, _ in needs} & asked}
        while True:
            view = self.choices.having(out)
            said = {n: tests.get(n) for n in asked}
            said = {n: w(view) if callable(w) else w for n, w in said.items()}
            why = {n: said[n] or A.unmet(view, n) for n in asked}
            why = {n: w for n, w in why.items() if w and A.active(view, n)}
            if not why:
                admit(view)
                out = {n: view.get(n) for n in out}  # (as the record holds them)
                break
            for name, reason in why.items():
                hint = "hint" if name in self.choices.hints else "default"
                said = source if name in numbers else hint
                out[name] = self.choices.general(name)
                mine[name] = (out[name], f"{said}, not applied: {reason}")
        mine |= {n: (v, source) for n, v in out.items() if n not in mine}
        if mine:
            self.folds[label] = mine
        return out

    def resolve(self, values: dict, source: str):
        """Choices left to a rule of the plan's sizes, at the numbers it gives:
        `source` says which rule (`notes`)."""
        self.notes |= dict.fromkeys(values, source)
        self.choices = self.choices.having(values)
        return self.cascade()

    def seal(self, names) -> None:
        """The selectors of the records an elimination was prepared with: a later fall
        back of one is refused."""
        self.sealed = self.sealed | frozenset(names)

    def explain(self):
        """Every choice that is not at its general value, or that fell back: its
        value, its source, its accuracy class."""
        opt = self.choices
        layout = "hint" if "form.layout" in opt.hints else "default"
        rows = [
            dict(
                choice="form.layout",
                value=opt.form.layout,
                source=self.notes.get("form.layout") or layout,
                accuracy="order",
            )
        ]
        for name, general, decides, accuracy, measured in declared():
            if name not in self.notes and opt.get(name) == general:
                continue
            source = self.notes.get(name) or (
                "hint"
                if name in opt.hints
                else self.notes.get("launch.shape") or "default"
                if measured and opt.launch.shape
                else "default"
            )
            rows.append(
                dict(choice=name, value=opt.get(name), source=source, accuracy=accuracy)
            )
            if name in A.ASSUMES and A.active(opt, name):
                rows[-1]["assumes"] = A.ASSUMES[name]
        accuracy = {name: a for name, _, _, a, _ in declared()}
        for label, mine in self.folds.items():
            rows += [
                dict(choice=f"{n} [{label}]", value=v, source=w, accuracy=accuracy[n])
                for n, (v, w) in mine.items()
            ]
        return rows

    def lines(self) -> list:
        """`explain` as EXPLAIN's lines."""
        return [
            f"  choice {r['choice']} = {r['value']!r}  [{r['source']}]"
            f"  ({r['accuracy']})"
            for r in self.explain()
        ]

    def specializations(self):
        """The plan's specialization records: record -> its choices, or in words why
        the plan has none."""
        opt = self.choices
        return {
            record: {name: opt.get(name) for name in r.choices}
            if opt.selects(record)
            else self.notes.get(r.asks[0]) or A.absent(opt, record)
            for record, r in RECORDS.items()
        }


__all__ = ["Policy"]
