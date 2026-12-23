# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The objective contract.

An objective is a frozen dataclass whose fields are its settings (every one
result-moving, so every one in the problem's signature). It names the roles it reads
(`roles`: each `Role`'s name and the variable type its family must have;
`roles_for(landmark)` instead where they depend on its settings or on the landmark it
observes), the per-observation data it reads (`data`), the landmark types it observes,
its residual unit, and writes `residual(x)`: the residual rows, a valid flag and a
weight, as `dsolve.expr` nodes of the inputs `x` hands it. The LOSS IS NOT INSIDE: whoever
linearizes the objective (`compiler.plan.torch`, the generated kernels) applies the
family's `Loss` once, to the linearization and to the merit, with the family's weight
times the objective's.

Input names are fixed here (`Inputs`), so every linearizer feeds the same names:
  role value components   "<role>.<storage name>"      at the role's index level
  role tangent             "d.<role>.<k>"               (absent when nothing of the role
                                                        moves)
  landmark value / tangent "landmark.<storage name>", "d.landmark.<k>"
  anchored landmark pixel  "landmark.u", "landmark.v"
  data components          "data.<name>.<k>"            at the observation level
  camera image size        "<role>.width", "<role>.height"
A data read names a declared `Datum`, and its size if it restates it (`Inputs.data`);
any other read is refused by name.

The tangent contract: the objective applies a role's step itself. `x.value(role)` is the
value at the linearization point and `x.tangent(role)` the step's symbols; the residual
reads the value at the step, `x.perturbed(role)` (=
`x.vartype(role).perturb(x.value(role), x.tangent(role))`, the first-order perturbation,
not the exact `retract`), and dsolve differentiates it at a zero step. (Ceres hands a cost
function the ambient values and applies the manifold's Jacobian itself; here a residual
of `x.value(role)` alone has a zero Jacobian, and the role would never move.) So
`Problem.add` refuses (code `role`) a role whose family moves but whose tangent reaches
no residual row; a role read for its value only is declared
`Role(name, type, moves=False)`. A landmark's value read without its step is refused
too (code `landmark`): `x.inverse_depth()` reads an anchored depth at the step.

What the contract leaves to a comparison. With Ceres, it is like for like only in the
same chart: `SE3<left_cam_from_world>`'s rotation step w turns by |w|, Ceres' quaternion
delta by twice its norm (`geometry.manifolds.SE3Left`), and neither the Jacobi scaling
nor the step norm is invariant to a chart's scale, so one minimum does not promise the
same iterations or the same tolerance stop; the Jacobian, the step and the damping
change chart together. A hold acts on tangent coordinates (`Problem.variables`): a held
`tx` of a right-perturbed pose holds its local step tau_x, not the world x of its
translation, and a held rotation component is not a subset of an ambient quaternion; on
an additive type the two agree. The inverse-ray qualification: a host camera's moved ray
is evaluated by a fixed number of Newton steps (`REFRESH_NEWTON`, 2 on RADIAL) and
differentiated by the implicit-function rule (`cameras.base.implicit_move_ray`, RADIAL's
`undistort`), exact for a solved inverse, not the derivative of the finite iteration. A
`VarType` that overrides its `perturb` or `retract` owns their first-order agreement.

Masking, the rule for every expression a linearizer differentiates (objectives, and the
losses of `factors.loss`): where an operation is unsafe for some inputs (sqrt at 0,
whose derivative is infinite; a division by 0; log at 0), select a safe operand BEFORE
it, `sqrt(where(ok, s, 1.0))`, then select the result, `where(ok, ..., fallback)`.
Masking only the result leaves a NaN in the derivatives (0 times an infinite
derivative), and a tiny epsilon in place of the select underflows in fp32.
`examples/04_custom_factor.py` follows it at a position equal to its beacon.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import ClassVar

from dsolve.errors import Refusal, Refused, refuse_setting
from dsolve.expr import digest
from dsolve.geometry.landmarks import AnchoredDepth
from dsolve.geometry.manifolds import SE3, SE3_CONVENTIONS, VarType, mismatch


def optional(default=False, *, kw_only=False, omit_default=False):
    """A setting that turns on an extension of an objective: its
    data with it, so BOTH (`problem.bindtime`); in the settings only when it differs
    from `default`. `omit_default` also omits an unset extension from binding-time
    inputs."""
    return field(
        default=default,
        kw_only=kw_only,
        metadata={"optional": True, "bind": "both", "omit_default": omit_default},
    )


@dataclass(frozen=True)
class Role:
    """A variable an objective reads: its `name` (a key of `Problem.add(refs=...)`) and
    `vartype`, the type its family must have -- a `VarType` (`R(3)`, `LogScale()`,
    `SE3("world_from_cam")`: bound as `manifolds.mismatch` says, the kind, an R's width,
    an SE3's convention, a camera's model object and free set), a VarType class (any of
    its types: `Camera`, any model and free set) or a tuple of these (any one:
    `ANY_SE3`, an SE3 pose in either convention). `moves=False` declares a read of the
    value only: the residual does not apply the role's tangent (module docstring, the
    tangent contract), and `Problem.add` does not ask it to."""

    name: str
    vartype: object
    moves: bool = field(default=True, kw_only=True)

    def __post_init__(self):
        if not self.alternatives or not all(
            isinstance(t, VarType) or isinstance(t, type) and issubclass(t, VarType)
            for t in self.alternatives
        ):
            raise TypeError(
                f"Role({self.name!r}, {self.vartype!r}): the role's type is a VarType "
                "(R(3), SE3(...), "
                "LogScale(), ...), a VarType class (Camera) or a tuple of these"
            )

    @property
    def alternatives(self) -> tuple:
        return self.vartype if isinstance(self.vartype, tuple) else (self.vartype,)

    def binds(self, vt) -> bool:
        """Whether a family of type `vt` fills the role."""
        return any(
            isinstance(vt, t) if isinstance(t, type) else mismatch(t, vt) is None
            for t in self.alternatives
        )

    def describe(self) -> str:
        return " or ".join(
            t.__name__ if isinstance(t, type) else t.tag() for t in self.alternatives
        )


#: an SE3 pose in either convention: the role of an objective that reads the family's
#: own perturbation
ANY_SE3 = tuple(SE3(c) for c in SE3_CONVENTIONS)


@dataclass(frozen=True)
class Datum:
    """Per-observation data an objective reads: `name` (a key of
    `Problem.add(data=...)`) and the per-observation `shape` (() for a scalar).
    `vartype`: the VarType each row is a value of (None: plain numbers), its rows
    checked wherever the data enter (`Problem.add`, a scene's
    `load`) as a family's initial rows are: an SE3 row's R a rotation (a
    3x4 [R | t]'s reshape(12) refused)."""

    name: str
    shape: tuple = ()
    vartype: VarType | None = field(default=None, kw_only=True)
    units: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.vartype is not None and tuple(self.shape) != (
            len(self.vartype.storage),
        ):
            raise TypeError(
                f"Datum({self.name!r}, {self.shape!r}): a {self.vartype.tag()} row "
                f"stores {len(self.vartype.storage)} components {self.vartype.storage}"
            )

    @property
    def size(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n


@dataclass(frozen=True)
class Residual:
    """An objective's output: `rows` (residual components), `valid` (an observation that
    is not valid gets no linearization weight; its merit is the loss's `invalid` rule)
    and `weight` (multiplies the family's)."""

    rows: tuple
    valid: object = True
    weight: object = 1.0


class Inputs:
    """The inputs an objective reads, declared in `g` on first use under the fixed names
    (module docstring). `types`: role -> VarType of its family; `free`: role -> whether
    its tangent moves (a held family, or a family without free components, has no
    tangent); `levels`: role -> the loop level its index varies over; `landmark`: the
    landmark family's kind (AnchoredDepth / Point3) or None, `landmark_free` whether it
    moves; `obs_level` the observation level; `landmark_level` the landmark's; `datums`:
    the objective's `data` declarations, the only data `data` reads. `declared` records
    every name asked for (what to feed)."""

    def __init__(
        self,
        g,
        *,
        types: dict,
        free: dict,
        levels: dict,
        datums: tuple,
        landmark=None,
        landmark_free: bool = False,
        obs_level: tuple = (),
        landmark_level: tuple = (),
    ):
        self.g, self.types, self.free, self.levels = (
            g,
            dict(types),
            dict(free),
            dict(levels),
        )
        self.datums = {d.name: d for d in datums}
        self.landmark_kind, self.landmark_free = landmark, bool(landmark_free)
        self.obs_level, self.landmark_level = tuple(obs_level), tuple(landmark_level)
        self.declared: dict = {}

    def _in(self, name: str, level: tuple, what: tuple):
        self.declared[name] = what
        return self.g.input(name, level)

    def vartype(self, role: str):
        """The type of the family the role reads; a role the objective does not declare
        is refused by name."""
        vt = self.types.get(role)
        if vt is None:
            raise Refused(
                [
                    Refusal(
                        "role",
                        f"role {role!r}",
                        f"a read of the role {role!r}",
                        "the objective declares "
                        f"no role {role!r} (its roles: {sorted(self.types)})",
                        f"declare Role({role!r}, <its type>) in its roles",
                    )
                ]
            )
        return vt

    # the reads below look up through this one: a subclass's vartype renames, they get
    # it renamed
    _type = vartype

    def value(self, role: str) -> list:
        vt = self._type(role)
        return [
            self._in(f"{role}.{c}", self.levels[role], ("value", role, k))
            for k, c in enumerate(vt.storage)
        ]

    def tangent(self, role: str):
        """The role's tangent symbols, or None when nothing of it moves."""
        vt = self._type(role)
        if not self.free[role]:
            return None
        return [
            self._in(f"d.{role}.{k}", self.levels[role], ("tangent", role, k))
            for k in range(vt.tangent)
        ]

    def perturbed(self, role: str) -> list:
        """The role's value at the step,
        `vartype(role).perturb(value(role), tangent(role))` (module docstring, the
        tangent contract): the first-order perturbation dsolve differentiates at a zero
        step, not the exact `retract`; the value alone when nothing of the role
        moves."""
        return self.vartype(role).perturb(self.value(role), self.tangent(role))

    def landmark(self) -> tuple:
        """(value components, tangent symbols or None) of the observed landmark."""
        vt = self.landmark_kind.chart
        val = [
            self._in(f"landmark.{c}", self.landmark_level, ("landmark", None, k))
            for k, c in enumerate(vt.storage)
        ]
        tan = None
        if self.landmark_free:
            tan = [
                self._in(
                    f"d.landmark.{k}",
                    self.landmark_level,
                    ("landmark_tangent", None, k),
                )
                for k in range(vt.tangent)
            ]
        return val, tan

    def inverse_depth(self):
        """The observed anchored depth's inverse depth at the step (its chart's
        perturbation, as `perturbed` gives a role's)."""
        if not isinstance(self.landmark_kind, AnchoredDepth):
            raise refuse_setting(
                "x.inverse_depth()",
                type(self.landmark_kind).__name__,
                "the landmark is no AnchoredDepth",
                "read it with x.landmark_kind.chart.perturb(*x.landmark())",
            )
        return self.landmark_kind.chart.perturb(*self.landmark())[0]

    def anchor_pixel(self) -> list:
        """An anchored landmark's host pixel (u, v)."""
        return [
            self._in(f"landmark.{c}", self.landmark_level, ("pixel", None, k))
            for k, c in enumerate("uv")
        ]

    def data(self, name: str, size: int | None = None) -> list:
        """The datum `name`'s components (row-major), its `Datum.size` of them; a `size`
        given restates it, refused otherwise."""
        d = self.datums.get(name)
        requested = f"x.data({name!r})" if size is None else f"x.data({name!r}, {size})"
        if d is None:
            raise Refused(
                [
                    Refusal(
                        "data",
                        f"data {name!r}",
                        requested,
                        f"the objective declares no datum {name!r} "
                        f"(its data: {sorted(self.datums)})",
                        f"declare Datum({name!r}, shape) in its `data`",
                    )
                ]
            )
        if size is not None and size != d.size:
            raise Refused(
                [
                    Refusal(
                        "data",
                        f"data {name!r}",
                        requested,
                        f"Datum({name!r}, {d.shape}) holds {d.size} "
                        "components per observation",
                        f"read x.data({name!r}), or x.data({name!r}, {d.size})",
                    )
                ]
            )
        return [
            self._in(f"data.{name}.{k}", self.obs_level, ("data", name, k))
            for k in range(d.size)
        ]

    def image_size(self, role: str) -> tuple:
        """(width, height) of the camera row the role reads."""
        self._type(role)
        return tuple(
            self._in(f"{role}.{c}", self.levels[role], ("image_size", role, k))
            for k, c in enumerate(("width", "height"))
        )


class Objective:
    """The base of every objective (module docstring). Subclasses are frozen
    dataclasses."""

    name: ClassVar[str]
    # the roles it reads, whatever it observes (`roles_for`'s default)
    roles: ClassVar[tuple | None] = None
    data: ClassVar[tuple] = ()
    # the landmark classes it observes (Point3, ...); () = a NoLandmark objective
    landmarks: ClassVar[tuple] = ()
    unit: ClassVar[str | None] = None  # "pixels": its loss scale must be Pixels(...)
    # whether a class may round its data to fp32 before its residual is formed: True,
    # the fused single-precision classes serve it; False, a class that keeps its data
    # in fp64 (the general class, or the pointwise class on its fp64 record). Safe where
    # fp32 resolves every difference of its data that the residual takes, not for a
    # difference far below the data's magnitude (docs/dsolve.md)
    fp32_data: ClassVar[bool] = False

    def roles_for(self, landmark) -> tuple:
        """The roles it reads when observing `landmark` (a landmark kind, or None):
        `roles`. An objective whose roles depend on its settings or on the landmark
        overrides this instead."""
        if self.roles is None:
            raise TypeError(
                f"{type(self).__name__} declares no roles: set `roles: ClassVar[tuple] "
                "= (Role(...), ...)`, or override roles_for(landmark)"
            )
        return self.roles

    def residual(self, x: Inputs) -> Residual:
        raise NotImplementedError

    def check(self, where: str, refs: dict, incidence, out) -> None:
        """Objective-specific refusals (added to `out`, a `dsolve.errors.Collector`); refs
        are already well-formed. This one applies `check_types` to the refs' families'
        types: an override calls it (`super().check`) before its own."""

        def at(role: str) -> str:
            return f"{where} ref {role!r}"

        lm, types = incidence.landmark, {k: r.family.type for k, r in refs.items()}
        self.check_types(at, types, None if lm is None else lm.kind, out)

    def check_types(self, at, types: dict, landmark, out) -> None:
        """Refusals (added to `out`, each placed at `at(role)`) of its roles' types
        `types` ({role: VarType}) observing `landmark` (a landmark kind, or None) that
        the roles declare and the objective does not build: the one rule of a problem
        (`check`) and of the IR (`ir.checks`)."""

    def settings(self) -> dict:
        """Every field, an `optional` one only when it is set."""
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if not f.metadata.get("optional") or getattr(self, f.name) != f.default
        }

    def expression_digest(self, x: Inputs) -> str:
        """Structural identity of the symbolic residual, validity and weight,
        independent of node IDs."""
        residual = self.residual(x)
        return digest(
            [x.g.lift(r) for r in (*residual.rows, residual.valid, residual.weight)]
        )

    def describe(self) -> dict:
        return {
            "objective": self.name,
            "implementation": [type(self).__module__, type(self).__qualname__],
            **self.settings(),
        }
