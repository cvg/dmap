# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Refusals: why a request cannot be served, and what to change.

A `Refusal` names one failing reason: a stable `code`, `where` it was found, what was
`requested`, the `reason` and the `change` that would make the request acceptable.
Validation collects every reason first and raises them together as one `Refused` (before
any large allocation), so a caller fixes a problem in one round instead of one error at
a time.
"""

from __future__ import annotations

from dataclasses import dataclass

# the codes a refusal may carry, each with what it means
CODES = {
    "unknown_family": "a ref, gauge or phase names a family the problem does not have",
    "duplicate_name": "a family or factor name is used twice",
    "role": (
        "a factor's refs do not match its objective's roles, or a ref's family has the "
        "wrong type"
    ),
    "index": "an index array has the wrong dtype, shape or range",
    "data": "a data array is missing, unexpected, or has the wrong shape",
    "unit": "a loss scale is given in the wrong unit",
    "landmark": (
        "an objective cannot observe this landmark type, or the incidence does not fit "
        "the landmark"
    ),
    "bounds": (
        "bounds that the variable's chart cannot hold, or an initial value outside them"
    ),
    "camera": "a camera parameter or image size the objective needs is missing",
    "gauge": "a gauge that does not fit its family",
    "phase": "phases that do not fit the solver or the families",
    "setting": "a setting outside its domain",
    "order": "a table declared sorted that is not: no route serves it",
    "not_built": "a valid request that this release does not implement yet",
    "nonstationary": (
        "a statistical query at a state whose gradient exceeds its tolerance"
    ),
    "singular": "a query that inverts an operator that does not factor",
    "cancellation": (
        "a step refused where `schur.recover` would cancel past its tolerance: a "
        "view's recovered diagonal under the fp32 basis Gram's rounding over "
        "`schur.recover_tolerance`, or its relative rotation off O(3) past fp32 storage"
    ),
}


@dataclass(frozen=True)
class Refusal:
    """One failing reason. `code` is one of `CODES`; `where` locates it (a family,
    factor or setting name); `requested` is what was asked; `reason` why it cannot be
    served; `change` what to do instead."""

    code: str
    where: str
    requested: str
    reason: str
    change: str

    def __post_init__(self):
        if self.code not in CODES:
            raise ValueError(
                f"Refusal code {self.code!r} is not registered in dsolve.errors.CODES"
            )
        if not self.change:
            raise ValueError(
                "a Refusal names the change that would make the request acceptable"
            )

    def __str__(self) -> str:
        return (
            f"[{self.code}] {self.where}: {self.requested} -- {self.reason}; change: "
            f"{self.change}"
        )


class Refused(ValueError):
    """Every reason a request was refused, reported at once (`refusals`, in the order
    they were found)."""

    def __init__(self, refusals):
        self.refusals = tuple(refusals)
        if not self.refusals:
            raise ValueError("Refused needs at least one Refusal")
        lines = "\n".join(f"  {r}" for r in self.refusals)
        super().__init__(f"{len(self.refusals)} refusal(s):\n{lines}")

    @property
    def codes(self) -> tuple:
        """The refusals' codes, in order (`dsolve.errors.CODES` says what each means)."""
        return tuple(r.code for r in self.refusals)


class Collector:
    """Collects refusals during a validation pass; `raise_any()` raises them
    together."""

    def __init__(self):
        self.refusals: list = []

    def add(
        self, code: str, where: str, requested: str, reason: str, change: str
    ) -> None:
        self.refusals.append(Refusal(code, where, requested, reason, change))

    def extend(self, refusals) -> None:
        self.refusals.extend(refusals)

    def __bool__(self) -> bool:
        return bool(self.refusals)

    def raise_any(self) -> None:
        if self.refusals:
            raise Refused(self.refusals)


def refuse_setting(where: str, requested: str, reason: str, change: str) -> Refused:
    """One `setting` refusal, raised by a settings constructor for a value outside its
    domain:
    `raise refuse_setting("TrustRegion.scope", repr(scope), "...", "set one of
    ...")`."""
    return Refused([Refusal("setting", where, requested, reason, change)])


def not_built(where: str, requested: str, reason: str, change: str) -> Refused:
    """One `not_built` refusal (`raise not_built(...)`)."""
    return Refused([Refusal("not_built", where, requested, reason, change)])


__all__ = ["CODES", "Collector", "Refusal", "Refused"]
