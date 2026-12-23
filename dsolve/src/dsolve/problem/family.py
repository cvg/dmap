# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Variable and landmark families, refs into them, bounds and camera rows.

A family is `count` rows of one type (a `dsolve.geometry` manifold or a
`dsolve.cameras.Camera`), stored as `init` (count, width) in the type's storage order (an
SE3 row: R row-major (9), t (3); a camera row: the COLMAP parameters). `family[index]`
is a `Ref`: the row each observation uses. Landmark families are eliminated per
landmark; variable families are retained (the reduced system's columns).
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass

import numpy as np

from dsolve.errors import Collector, Refusal, Refused
from dsolve.geometry.landmarks import AnchoredDepth, Point3
from dsolve.geometry.manifolds import VarType, has_manifold
from dsolve.geometry import poses

# the rotation checks, tolerances and defect are geometry's, which the IR's checks read
# too (`problem.problem` and tests read them here, ROTATION_TOL among them)
from dsolve.geometry.poses import (  # noqa: F401
    ROTATION_TOL,
    SOURCE_INPUT_TOL,
    SOURCE_TOL,
    source_defect,
)

from . import _arrays as A
from .incidence import Index
from .settings import Gauge


@dataclass(frozen=True)
class Bounds:
    """Box bounds on a family's storage components: `lower` / `upper` each None, one
    number for every component, or a tuple with one entry per storage component (None
    or +-inf: unbounded), or a (count, width) array for per-row bounds.
    A step is projected onto the box."""

    lower: object = None
    upper: object = None

    def sides(self, width: int) -> tuple:
        """(lo, hi), each (width,) or (count, width); infinities where unbounded."""
        return tuple(
            _side(v, width, sign) for v, sign in ((self.lower, -1.0), (self.upper, 1.0))
        )

    def finite(self, width: int) -> np.ndarray:
        """(1 or count, width) bool: bounded components, preserving their rows."""
        lo, hi = self.sides(width)
        return (np.isfinite(lo) | np.isfinite(hi)).reshape(-1, width)

    @property
    def box(self) -> tuple:
        """(lower, upper) as a digest reads them (`problem.bindtime`): a number or a
        tuple's entries as floats (None: unbounded), per-row bounds float64."""
        return tuple(_box(v) for v in (self.lower, self.upper))


def lower(value) -> Bounds:
    """`Bounds(lower=value)`: e.g. `dsolve.lower(1e-6)` keeps an inverse depth above
    1e-6."""
    return Bounds(lower=value)


def upper(value) -> Bounds:
    """`Bounds(upper=value)`: e.g. `dsolve.upper(1.0)` keeps every storage component of a
    family at or below 1."""
    return Bounds(upper=value)


def _side(v, width: int, sign: float) -> tuple:
    if v is None:
        return (sign * math.inf,) * width
    if isinstance(v, (int, float)):
        return (float(v),) * width
    a = np.asarray(_plain(v), dtype=object)
    if A.is_array(v):
        a = a.reshape(A.shape(v))
    out = np.asarray(np.where(np.equal(a, None), sign * math.inf, a), dtype=np.float64)
    return tuple(out) if out.ndim == 1 else out


def _box(v):
    if v is None or isinstance(v, (tuple, list)):
        return v and tuple(_box(x) if isinstance(x, list) else x for x in _plain(v))
    return A.host(v).astype(np.float64, copy=False) if np.ndim(v) else float(v)


def _plain(v):
    if v is None or isinstance(v, (int, float)):
        return v
    return [
        None if x is None else float(x) if np.ndim(x) == 0 else _plain(x) for x in v
    ]


@dataclass(frozen=True, eq=False)
class CameraRows:
    """A camera family's initial rows with their image sizes: `params` (C, n) in COLMAP
    order, `image_size` (C, 2) as (width, height) in pixels. The reprojection's
    visibility test needs the target camera's image extent."""

    params: object
    image_size: object


@dataclass(frozen=True, eq=False)
class Ref:
    """Which row of `family` each observation of `index.incidence` uses."""

    family: object
    index: Index


def _problem(family):
    problem = family._problem()
    if problem is None:
        raise Refused(
            [
                Refusal(
                    "unknown_family",
                    family.name,
                    "a released Problem",
                    "the family does not own its Problem",
                    "keep the Problem alive while its family's problem is used",
                )
            ]
        )
    return problem


class VariableFamily:
    """A retained family (poses, cameras, scales): `count` rows of `type`. `constant`: a
    (count,) bool mask of rows held fixed, or (count, tangent) of components held fixed
    (Ceres' SubsetManifold per row), or None; assigning it later (freezing a built
    problem's families) is checked as `Problem.variables` checks it; `bounds`: box
    bounds on the storage components; `image_size`: (count, 2) for camera families."""

    landmark = False
    problem = property(_problem)

    def __init__(
        self,
        problem,
        name: str,
        type: VarType,
        init,
        constant=None,
        bounds: Bounds | None = None,
        image_size=None,
    ):
        self._problem, self.name, self.type = weakref.ref(problem), name, type
        # image sizes are structure: a frozen copy, its contents fingerprinted
        self.init, self.bounds, self.image_size = init, bounds, A.frozen(image_size)
        self._constant = constant  # checked by Problem.variables

    @property
    def constant(self):
        return self._constant

    @constant.setter
    def constant(self, mask) -> None:
        out = Collector()
        check_constant(f"variables {self.name!r}", self.type, self.count, mask, out)
        out.raise_any()
        self._constant = mask

    @property
    def count(self) -> int:
        return A.shape(self.init)[0]

    @property
    def width(self) -> int:
        return len(self.type.storage)

    def rows(self):
        """The initial values as (count, width), the caller's array type."""
        return self.init.reshape(self.count, self.width)

    def __getitem__(self, index: Index) -> Ref:
        if not isinstance(index, Index):
            raise TypeError(
                f"{self.name}[...]: index with an incidence's Index (obs.host, "
                f"obs.target.map(table)), not {type(index).__name__}"
            )
        return Ref(self, index)

    def __repr__(self):
        return f"VariableFamily({self.name!r}, {self.type.tag()}, count={self.count})"


class LandmarkFamily:
    """An eliminated family: `count` landmarks of `landmark` (AnchoredDepth: an inverse
    depth along the host pixel's ray, with `host` (N,) and `pixel` (N, 2); Point3: a
    world point). `type` is the landmark's chart. `ordered`: `host` declared
    nondecreasing (`Problem.landmarks`)."""

    landmark = True
    problem = property(_problem)

    def __init__(
        self,
        problem,
        name: str,
        landmark,
        init,
        host=None,
        pixel=None,
        bounds: Bounds | None = None,
        ordered: bool = False,
    ):
        self._problem, self.name, self.kind, self.init = (
            weakref.ref(problem),
            name,
            landmark,
            init,
        )
        self.host, self.pixel, self.bounds = host, pixel, bounds
        self.ordered = ordered

    @property
    def type(self) -> VarType:
        return self.kind.chart

    @property
    def count(self) -> int:
        return A.shape(self.init)[0]

    @property
    def width(self) -> int:
        return len(self.type.storage)

    def rows(self):
        return self.init.reshape(self.count, self.width)

    def __repr__(self):
        return (
            f"LandmarkFamily({self.name!r}, "
            f"{type(self.kind).__name__}<{self.type.tag()}>, count={self.count})"
        )


# --------------------------------------------------------------------------- validation
def check_rows(where: str, vt: VarType, init, out: Collector) -> bool:
    width = len(vt.storage)
    if not A.is_array(init) or A.dtype_kind(init) != "float":
        out.add(
            "data",
            where,
            f"init {A.describe(init)}",
            "initial values are a floating-point array",
            f"pass a (count, {width}) float array",
        )
        return False
    s = A.shape(init)
    if not (len(s) == 2 and s[1] == width) and not (width == 1 and len(s) == 1):
        out.add(
            "data",
            where,
            f"init of shape {s}",
            f"{vt.tag()} stores {width} components {vt.storage}",
            f"pass a (count, {width}) array" + (" or (count,)" if width == 1 else ""),
        )
        return False
    return True


def check_rotations(where: str, vt: VarType, init, out: Collector) -> None:
    """`geometry.poses.check_rotations` of an SE3 family's rows."""
    if vt.kind == "SE3" and A.shape(init)[0]:
        poses.check_rotations(where, A.host(init), out)


def check_source_rotations(
    where: str, vt: VarType, init, out: Collector, tol: float = SOURCE_TOL
) -> None:
    """`geometry.poses.check_source_rotations` of an SE3 family's rows a derived family
    reads."""
    if vt.kind == "SE3":
        poses.check_source_rotations(where, A.host(init), out, tol)


def check_bounds(where: str, vt: VarType, init, bounds, out: Collector) -> None:
    if bounds is None:
        return
    if not isinstance(bounds, Bounds):
        out.add(
            "bounds",
            where,
            repr(bounds),
            "bounds are a dsolve.problem.Bounds",
            "pass dsolve.lower(x), dsolve.upper(x) or Bounds(lower, upper)",
        )
        return
    width = len(vt.storage)
    count = A.shape(init)[0]
    try:
        lo, hi = (np.asarray(v) for v in bounds.sides(width))
        if any(v.shape not in ((width,), (count, width)) for v in (lo, hi)):
            raise ValueError("wrong bound shape")
    except (TypeError, ValueError):
        out.add(
            "bounds",
            where,
            repr(bounds),
            "invalid bound shape or values",
            f"pass one number, {width} entries, or a ({count}, {width}) array",
        )
        return
    if np.isnan(lo).any() or np.isnan(hi).any():
        out.add(
            "bounds",
            where,
            repr(bounds),
            "a NaN bound",
            "use None or +-inf for an unbounded side",
        )
        return
    if (lo > hi).any():
        out.add(
            "bounds",
            where,
            repr(bounds),
            "a lower bound above its upper bound",
            "order the bounds",
        )
        return
    bounded = np.flatnonzero(
        ((lo != -math.inf) | (hi != math.inf)).reshape(-1, width).any(0)
    )
    try:
        boundable = set(vt.boundable)
    except ValueError as e:  # storage unlike the tangent, no `boundable` declared
        if len(bounded):
            out.add(
                "bounds",
                where,
                f"bounds on {[vt.storage[k] for k in bounded]}",
                str(e),
                "declare the boundable components in the type's manifold, or drop the "
                "bounds",
            )
        return
    named = [vt.storage[k] for k in bounded if k not in boundable]
    if named:
        out.add(
            "bounds",
            where,
            f"bounds on {named}",
            f"{vt.tag()} can bound only {[vt.storage[k] for k in sorted(boundable)]}",
            "bound only those components",
        )
        return
    if A.is_array(init) and A.dtype_kind(init) == "float":
        # Keep uniform boxes' fp64 validation on the initial values' device.
        x = init.reshape(count, width)
        if lo.ndim != 1 or hi.ndim != 1 or not str(x.dtype).endswith("float64"):
            x = np.asarray(A.host(x), dtype=np.float64)
        outside = (
            any(
                bool((x[:, k] < float(lo[k])).any())
                or bool((x[:, k] > float(hi[k])).any())
                for k in range(width)
            )
            if lo.ndim == hi.ndim == 1
            else bool(((x < lo) | (x > hi)).any())
        )
        if outside:
            out.add(
                "bounds",
                where,
                repr(bounds),
                "initial values lie outside the bounds",
                "start inside the box (clamp the initial values)",
            )


def check_variable(
    problem, name: str, vt, init, constant, bounds, image_size, out: Collector
) -> None:
    where = f"variables {name!r}"
    if not isinstance(vt, VarType) or not (vt.kind == "Camera" or has_manifold(vt)):
        out.add(
            "role",
            where,
            repr(vt),
            "a family's type is a dsolve.geometry manifold or a dsolve.cameras.Camera",
            "pass SE3(...), LogScale(), R(n), Camera(model, free=...), ...",
        )
        return
    try:
        _ = vt.tangent_names  # required where the storage differs from the tangent
    except ValueError as e:
        out.add(
            "role",
            where,
            vt.tag(),
            str(e),
            "name the tangent components in the type's manifold",
        )
        return
    if check_rows(where, vt, init, out):
        check_bounds(where, vt, init, bounds, out)
        check_rotations(where, vt, init, out)
    count = A.shape(init)[0] if A.is_array(init) and A.shape(init) else 0
    check_constant(where, vt, count, constant, out)
    if image_size is not None:
        if vt.kind != "Camera":
            out.add(
                "camera",
                where,
                "image_size on a non-camera family",
                "only cameras have an image size",
                "drop image_size",
            )
        elif not A.is_array(image_size) or A.shape(image_size) != (count, 2):
            out.add(
                "camera",
                where,
                f"image_size {A.describe(image_size)}",
                "one (width, height) per camera row",
                f"pass a ({count}, 2) array",
            )


def check_constant(
    where: str, vt: VarType, count: int, constant, out: Collector
) -> None:
    if constant is not None and (
        not A.is_array(constant)
        or A.dtype_kind(constant) != "bool"
        or A.shape(constant) not in ((count,), (count, vt.tangent))
    ):
        out.add(
            "data",
            where,
            f"constant {A.describe(constant)}",
            "constant is a per-row or per-component bool mask",
            f"pass a ({count},) or ({count}, {vt.tangent}) bool array",
        )


def held_mask(fam, gauge) -> np.ndarray:
    """(count, tangent) bool: the components of `fam`'s rows held in every phase, by its
    constant rows or components and, under a Gauge naming it, its whole row 0."""
    out = np.zeros((fam.count, fam.type.tangent), bool)
    if fam.constant is not None:
        c = A.host(fam.constant).astype(bool)
        out |= c[:, None] if c.ndim == 1 else c
    if isinstance(gauge, Gauge) and gauge.kind != "none" and gauge.family == fam.name:
        out[:1] = True
    return out


def check_landmarks(
    name: str,
    landmark,
    init,
    host,
    pixel,
    bounds,
    out: Collector,
    *,
    pixel_schema=None,
) -> None:
    """Validate initial landmarks and anchor structure.

    pixel_schema is (shape, floating) when the compiler has declared, not yet
    received, host pixels. It runs the same shape/type check as complete values.
    """
    where = f"landmarks {name!r}"
    if not isinstance(landmark, (AnchoredDepth, Point3)):
        out.add(
            "landmark",
            where,
            repr(landmark),
            "a landmark is AnchoredDepth(chart) or Point3()",
            "pass AnchoredDepth(InvDepth()), AnchoredDepth(LogInvDepth()) or Point3()",
        )
        return
    vt = landmark.chart
    if check_rows(where, vt, init, out):
        check_bounds(where, vt, init, bounds, out)
    count = A.shape(init)[0] if A.is_array(init) and A.shape(init) else 0
    if isinstance(landmark, AnchoredDepth):
        if (
            host is None
            or not A.is_array(host)
            or A.dtype_kind(host) != "int"
            or A.shape(host) != (count,)
        ):
            out.add(
                "landmark",
                where,
                f"host {A.describe(host)}",
                "an anchored depth lives on its host view's ray",
                f"pass host= a ({count},) integer array of host views",
            )
        elif count and A.host(host).min() < 0:
            out.add(
                "index",
                where,
                "negative host views",
                "views are rows >= 0",
                "pass host views >= 0",
            )
        shape, floating = (
            pixel_schema
            if pixel_schema is not None
            else (
                (A.shape(pixel), A.dtype_kind(pixel) == "float")
                if A.is_array(pixel)
                else (None, False)
            )
        )
        if shape != (count, 2) or not floating:
            out.add(
                "landmark",
                where,
                f"pixel {A.describe(pixel)}",
                "an anchored depth lives on its host pixel's ray",
                f"pass pixel= a ({count}, 2) float array",
            )
    elif host is not None or pixel is not None or pixel_schema is not None:
        out.add(
            "landmark",
            where,
            "host / pixel on a Point3 family",
            "a world point has no anchor",
            "drop host and pixel",
        )
