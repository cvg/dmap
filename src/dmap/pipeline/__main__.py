# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
from __future__ import annotations

from dmap.cli import main

# `python -m dmap.pipeline`; importing the module (a package walk) runs nothing
if __name__ == "__main__":
    raise SystemExit(main())
