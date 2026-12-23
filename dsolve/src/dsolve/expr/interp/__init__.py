# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Build, evaluate and differentiate interpretations of the scalar graph."""

from __future__ import annotations


def handlers() -> dict:
    """Handler classes for the operation-completeness check."""
    from .build import Build
    from .diff import Diff
    from .eval import Eval

    return {"build": Build, "eval": Eval, "diff": Diff}


__all__ = ["handlers"]
