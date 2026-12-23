# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The int32 row-extent guard of the generated maps."""

from __future__ import annotations

from dsolve.errors import Refusal, Refused


def check_rows(family: str, n: int, *widths: int) -> None:
    """Refuse an overflowing row extent before compiling, allocating or launching a
    map."""
    width = max(int(w) for w in widths)
    if int(n) * width >= 2**31:
        raise Refused(
            [
                Refusal(
                    "not_built",
                    f"map family {family!r}",
                    f"N={n}, row width={width}",
                    "the generated map addresses in int32",
                    "use fewer rows",
                )
            ]
        )


__all__ = ["check_rows"]
