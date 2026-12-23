# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Trunk backends by name. A backend is a module of this package whose class implements
`dmap.pipeline.frontend`'s `Trunk` (and `Initializer` / `SharedForward` when the model
predicts geometry) on an upstream model package that is installed beside dmap.matcher, pinned
by commit, and imported only inside the backend's functions."""

from __future__ import annotations

import importlib

#: backend name -> "module:class"
BACKENDS = {
    "vggt_omega": "dmap.matcher.backends.vggt_omega:VGGTOmega",
    "pi4": "dmap.matcher.backends.pi4:Pi4",
    "loopmap": "dmap.matcher.backends.loopmap:LoopMap",
}


class UpstreamMissing(ImportError):
    """A backend's upstream model package is absent or not its pinned commit; the
    message has the install line."""


def backend(name: str):
    """The backend class `name`, its upstream package checked first (`UpstreamMissing`
    with the install line)."""
    if name not in BACKENDS:
        raise KeyError(f"no trunk backend {name!r}; the backends: {sorted(BACKENDS)}")
    module, _, attr = BACKENDS[name].partition(":")
    cls = getattr(importlib.import_module(module), attr)
    cls.upstream()
    return cls
