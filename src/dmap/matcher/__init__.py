# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""dmap.matcher: dense matching on a frozen feed-forward 3D trunk, for `dmap.pipeline`.

- a trunk backend (`backend("vggt_omega")`): one forward over a view set gives the
  tokens and the initial geometry;
- the matcher (`load_matcher`): a looped adaptor of trunk-provided blocks + overlap /
  descriptor heads, decoded per edge into a coarse warp (Triton argmax + windowed
  soft-argmax);
- the refiner (`load_refiner`): RoMa-Omega's convolutional cascade;
- the weights registry (`python -m dmap.matcher.weights list`).

The types and protocols it implements are `dmap.pipeline.frontend`'s, the one dmap
module dmap.matcher imports. A backend's upstream model package is installed beside dmap.matcher,
pinned by commit, and imported only inside the backend's functions, so `import dmap.matcher`
needs neither the trunk's code nor its licence (THIRD_PARTY.md).
"""

from __future__ import annotations

from .backends import BACKENDS, UpstreamMissing, backend
from .matcher import DenseMatcher, load_matcher
from .refiner import RefinerCascade, load_refiner

__all__ = [
    "BACKENDS",
    "DenseMatcher",
    "RefinerCascade",
    "UpstreamMissing",
    "backend",
    "load_matcher",
    "load_refiner",
]
