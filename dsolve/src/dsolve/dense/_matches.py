# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The floors a match store has passed (`ObservationContract`)."""

from dataclasses import dataclass

from dsolve.compiler.store import StoreTransform
from dsolve.expr import Graph
from dsolve.expr.observations import store_values


@dataclass(frozen=True)
class ObservationContract:
    """Certainty floors already applied to stored observations.

    Below `codec_floor`, both certainty and warp become zero. None disables
    that floor. Certainty at or below `min_certainty` becomes zero.
    """

    codec_floor: float | None
    min_certainty: float

    def transform(self) -> StoreTransform:
        """The `StoreTransform` that applies both floors where the producer stores its
        matches. A CPU call evaluates its expression graph, and the first store on a
        device target loads its kernel through the compiler's cache. Contracts of
        equal floors share one transform in a process, keyed by the floors' values
        read once (the codec floor None or a float, the certainty floor a float), so a
        later change to an object a field holds cannot reach a transform made before
        it."""
        codec = None if self.codec_floor is None else float(self.codec_floor)
        return StoreTransform.shared(_roots, codec, float(self.min_certainty))


def _roots(codec_floor, min_certainty):
    g = Graph()
    x, y, q = (g.input(n, ("lane",)) for n in ("x", "y", "q"))
    floors = codec_floor, min_certainty, False
    (x, c), (y, _) = store_values(x, q, *floors), store_values(y, q, *floors)
    return x, y, c
