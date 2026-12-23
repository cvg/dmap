# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Named reconstruction recipes and the models each supports."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from dsolve.errors import refuse_setting

if TYPE_CHECKING:
    from .config import Config


@dataclass(frozen=True)
class Method:
    name: str
    description: str
    defaults: Callable[[], "Config"]
    models: tuple[str, ...]  # Default first.


DEFAULT = "dmap-facto"
METHODS: dict[str, Method] = {}


def register(m: Method) -> Method:
    if m.name in METHODS:
        raise refuse_setting("method", m.name, "already registered", "use a new name")
    METHODS[m.name] = m
    return m


def method(name: str) -> Method:
    if not isinstance(name, str) or name not in METHODS:
        raise refuse_setting(
            "method", repr(name), "unknown method", f"choose from {', '.join(METHODS)}"
        )
    return METHODS[name]


def dmap_facto() -> "Config":
    from .config import Config

    return Config()


register(
    Method(
        DEFAULT,
        "Dense matching and dense bundle adjustment of photos or a video",
        dmap_facto,
        ("loopmap", "pi4", "vggt-omega"),
    )
)
