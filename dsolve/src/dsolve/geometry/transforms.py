# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Typed compositions of rigid transforms: the expression a derived pose is made of,
checked by the frames each transform maps between.

A `Source` is one family's row read as the transform `to_from_` (x_to = R x_from + t,
an SE3 row's storage [R row-major (9), t (3)]); `source` reads an SE3 family's row in
the direction its convention stores (world_from_cam: outer_from_body; cam_from_world:
body_from_outer). `Inverse(a)` and `Compose(a, b)` (a after b) build expressions; a
composition whose frames do not meet is refused when built. `chain` is an expression's
normal form: inverses pushed onto the sources, compositions flattened, a source next to
its own inverse cancelled (an exact identity, before any derivative is taken); `compose`
evaluates a chain from its sources' rows, numbers or `dsolve.expr` nodes alike. The keys
are the provenance: two equal keys in one expression are one row (`rename` changes
it).
"""

from __future__ import annotations

from dataclasses import dataclass

from .prims import add_v, matmul, matvec


@dataclass(frozen=True)
class Source:
    """The row of the source `key`, the transform from frame `from_` to frame `to`."""

    key: str
    to: str
    from_: str


@dataclass(frozen=True)
class Inverse:
    """The inverse transform of `arg`."""

    arg: object

    @property
    def to(self) -> str:
        return self.arg.from_

    @property
    def from_(self) -> str:
        return self.arg.to


@dataclass(frozen=True)
class Compose:
    """`left` after `right`: right's `to` frame is left's `from_`."""

    left: object
    right: object

    def __post_init__(self):
        if self.left.from_ != self.right.to:
            raise ValueError(
                f"Compose: {describe(self.left)} maps from {self.left.from_!r} but "
                f"{describe(self.right)} maps to {self.right.to!r}"
            )

    @property
    def to(self) -> str:
        return self.left.to

    @property
    def from_(self) -> str:
        return self.right.from_


def source(key: str, vt, body: str, outer: str) -> Source:
    """The SE3 family row `key` of type `vt` as the transform it stores: a
    world_from_cam row maps `body` coordinates into `outer`'s, a cam_from_world row
    `outer` into `body`'s."""
    if vt.kind != "SE3":
        raise ValueError(f"source {key!r}: a {vt.tag()} row is not a rigid transform")
    if vt.convention == "right_world_from_cam":
        return Source(key, outer, body)
    return Source(key, body, outer)


def between(node, to: str, from_: str):
    """`node` or its inverse, whichever maps `from_` into `to`."""
    if (node.to, node.from_) == (to, from_):
        return node
    if (node.from_, node.to) == (to, from_):
        return Inverse(node)
    raise ValueError(
        f"{describe(node)} maps {node.from_!r} into {node.to!r}, not {from_!r} into "
        f"{to!r}"
    )


def rename(node, keys: dict):
    """`node` with each source's key `k` read as `keys[k]` (its frames as they are):
    the provenance of its rows changed, e.g. two images' poses composed from distinct
    rows of the same sources."""
    if isinstance(node, Source):
        return Source(keys[node.key], node.to, node.from_)
    if isinstance(node, Inverse):
        return Inverse(rename(node.arg, keys))
    if isinstance(node, Compose):
        return Compose(rename(node.left, keys), rename(node.right, keys))
    raise TypeError(f"rename: {node!r} is not a transform expression")


def chain(node) -> tuple:
    """The normal form: ((key, inverted), ...) leftmost first; () is the identity."""
    if isinstance(node, Source):
        return ((node.key, False),)
    if isinstance(node, Inverse):
        return inverse(chain(node.arg))
    if isinstance(node, Compose):
        return normal(chain(node.left) + chain(node.right))
    raise TypeError(f"chain: {node!r} is not a transform expression")


def inverse(items: tuple) -> tuple:
    """The chain of the inverse of the chain `items`."""
    return tuple((k, not inv) for k, inv in reversed(items))


def normal(items: tuple) -> tuple:
    """`items` with every source next to its own inverse cancelled."""
    out = []
    for item in items:
        if out and out[-1] == (item[0], not item[1]):
            out.pop()
        else:
            out.append(item)
    return tuple(out)


def describe(node) -> str:
    """The expression as text, e.g. "frame * inverse(sensor)" (its normal form)."""
    items = chain(node)
    return " * ".join(f"inverse({k})" if inv else k for k, inv in items) or "identity"


#: the identity's 12 storage components
IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)


def invert(x: list) -> list:
    """The 12 storage components of the inverse of the row x: R^T, -R^T t."""
    Rt = [[x[3 * j + i] for j in range(3)] for i in range(3)]
    return sum(Rt, []) + [-v for v in matvec(Rt, x[9:12])]


def product(a: list, b: list) -> list:
    """The row of a after b: R_a R_b, R_a t_b + t_a."""
    Ra = [a[3 * i : 3 * i + 3] for i in range(3)]
    Rb = [b[3 * i : 3 * i + 3] for i in range(3)]
    return sum(matmul(Ra, Rb), []) + add_v(matvec(Ra, b[9:12]), a[9:12])


def compose(items: tuple, rows: dict) -> list:
    """The row of the chain `items` (`chain`) from `rows` (key -> its 12 components);
    a non-empty chain (the identity has no sources to read)."""
    if not items:
        raise ValueError("compose: the identity chain reads no row")
    out = None
    for key, inv in items:
        x = invert(rows[key]) if inv else list(rows[key])
        out = x if out is None else product(out, x)
    return out


__all__ = [
    "IDENTITY",
    "Compose",
    "Inverse",
    "Source",
    "between",
    "chain",
    "compose",
    "describe",
    "inverse",
    "invert",
    "normal",
    "product",
    "rename",
    "source",
]
