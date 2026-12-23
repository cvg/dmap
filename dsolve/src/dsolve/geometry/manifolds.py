# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Manifold charts, exact retractions and first-order perturbations on scalar
expressions or arrays."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from dsolve.errors import refuse_setting
from dsolve.expr import atan, cos, cut, exp, ge, log, lt, sin, sqrt, where
from .prims import (
    SE3_ROTATION,
    SE3_TRANSLATION,
    add_v,
    hat,
    matmul,
    matvec,
    scale_v,
    sub_v,
)


@dataclass(frozen=True, slots=True, weakref_slot=True)
class VarType:
    """A variable type, a value: `kind`, `tangent` (a step's dimension: Ceres'
    TangentSize), `convention` and `params` (a pose's convention; a `Camera`'s model and
    free parameter names); `tag()` spells them as a problem's signature carries them.
    The operations on a family's rows (storage, retraction, local coordinates,
    perturbation) are `ops`, the `Manifold` registered for its kind and convention: a
    VarType names a manifold and its chart, a `Manifold` implements them. `identity`:
    the class's in a structural key (`dsolve.ir.functions.declared`), which a subclass
    declares of its own."""

    identity = "dsolve.VarType"
    kind: str
    tangent: int
    convention: str = ""
    params: tuple = ()

    def tag(self) -> str:
        return (
            self.kind
            + (f"<{self.convention}>" if self.convention else "")
            + (f"[{','.join(map(str, self.params))}]" if self.params else "")
        )

    @property
    def ops(self) -> "Manifold":
        return _registered_ops(self)

    @property
    def storage(self) -> tuple:
        return self.ops.storage(self)

    @property
    def tangent_names(self) -> tuple:
        # an operations object outside `Manifold`: its default
        names = getattr(self.ops, "tangent_names", None)
        return Manifold.tangent_names(self.ops, self) if names is None else names(self)

    @property
    def step_components(self) -> tuple:
        return self.ops.step_components(self)

    def perturb(self, x: list, d: Optional[list]) -> list:
        return self.ops.perturb(self, x, d)

    def retract(self, x: list, d: list) -> list:
        return self.ops.retract(self, x, d)

    def local(self, x: list, y: list) -> list:
        return self.ops.local(self, x, y)

    def stopping_increment(self, x: list, g: list, project=None) -> list:
        return self.ops.stopping_increment(self, x, g, project)

    @property
    def boundable(self) -> tuple:
        return self.ops.boundable(self)

    @property
    def additive(self) -> tuple:
        return self.ops.additive(self)

    @property
    def scaled(self):
        """`ops.scaled(x, x0, s)`, where declared: `x` after the scene scales by `s`
        about the row `x0`."""
        return self.ops.scaled


#: the pose conventions `SE3` takes
SE3_CONVENTIONS = ("world_from_cam", "cam_from_world")
#: each convention's chart, as a VarType records it (its tag: a problem's signature
#: carries it)
_SE3_CHART = {
    "world_from_cam": "right_world_from_cam",
    "cam_from_world": "left_cam_from_world",
}


def SE3(convention: str = "world_from_cam") -> VarType:
    """A rigid pose, stored as 12 numbers [R row-major (9), t (3)] with 6 tangent
    components [w (3), tau (3)]. `convention` "world_from_cam": the row maps camera
    coordinates to world coordinates (t is the camera centre), and a step moves it on
    the right, R <- R Exp(w), t <- t + R tau. "cam_from_world": COLMAP's rows (world to
    camera), moved on the left, R <- Exp(w) R, t <- t + tau. As a frame of
    `Problem.images` a row is a rig's: world_from_rig, or rig_from_world under
    "cam_from_world"."""
    if convention not in _SE3_CHART:
        raise refuse_setting(
            "SE3",
            repr(convention),
            f"a convention, one of {SE3_CONVENTIONS}",
            f"pass one of {SE3_CONVENTIONS}",
        )
    return VarType("SE3", 6, _SE3_CHART[convention])


def R(n: int) -> VarType:
    """A vector of `n` real numbers; a step adds to it."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise refuse_setting(
            "R(n)", repr(n), "a positive integer", "pass a positive integer"
        )
    return VarType("R", n, params=(n,))


def InvDepth() -> VarType:
    """An inverse depth alpha = 1 / depth; a step adds to it (bound it below, e.g.
    `dsolve.lower(1e-6)`, to keep the point in front of its camera)."""
    return VarType("InvDepth", 1)


def LogScale() -> VarType:
    """The log of a positive scale (e.g. a depth map's unknown scale per view); a step
    adds to the log."""
    return VarType("LogScale", 1)


def LogInvDepth() -> VarType:
    """The inverse depth in its log chart: it stores alpha (the depth maps' 1 / depth),
    its tangent moves log(alpha) -- alpha <- alpha exp(d): a step cannot cross alpha =
    0, and Ceres' ambient norms (|x - x_cand|, |x|) stay in alpha, relative to it."""
    return VarType("LogInvDepth", 1)


def Scale() -> VarType:
    """A scale factor; a step adds to it. Keep it positive with the family's bounds
    (`Problem.variables(..., bounds=dsolve.lower(...))`)."""
    return VarType("Scale", 1)


class Manifold:
    """One kind's operations; a `VarType` delegates to its kind's instance
    (`ops_of`). `step_side`: "right" where `perturb(x, d)` is the transform x
    composed with the identity's perturbation, x * perturb(identity, d), exactly (a
    compiler may then differentiate a composed row relative to itself); None
    otherwise. A manifold is a value: a frozen, slotted dataclass declaring its
    `identity` (`VarType`'s)."""

    __slots__ = ()
    step_side = None

    def storage(self, vt: VarType) -> tuple:
        raise NotImplementedError

    def perturb(self, vt: VarType, x: list, d: Optional[list]) -> list:
        raise NotImplementedError

    def retract(self, vt: VarType, x: list, d: list) -> list:
        raise NotImplementedError

    def local(self, vt: VarType, x: list, y: list) -> list:
        raise NotImplementedError

    def tangent_names(self, vt: VarType) -> tuple:
        """The tangent components' names (what a `Phase` holds): a one-to-one chart's
        storage names; a type whose storage differs from its tangent names its own."""
        names = self.storage(vt)
        if len(names) != vt.tangent:
            raise ValueError(
                f"{vt.tag()} stores {len(names)} components and moves {vt.tangent}: "
                "its manifold names the tangent components (Manifold.tangent_names)"
            )
        return tuple(names)

    def step_components(self, vt: VarType) -> tuple:
        """The stored components whose change measures a step (Ceres' parameter
        tolerance, |x - x_cand|): every one."""
        return tuple(range(len(self.storage(vt))))

    def boundable(self, vt: VarType) -> tuple:
        """The storage components a bound may name: a one-to-one chart's every one (the
        Euclidean kinds); a type whose storage differs from its tangent names its own
        (SE3: its translation; a camera: its parameters)."""
        if len(self.storage(vt)) != vt.tangent:
            raise ValueError(
                f"{vt.tag()} stores {len(self.storage(vt))} components and moves "
                f"{vt.tangent}: its "
                "manifold names the components a bound may name (Manifold.boundable)"
            )
        return tuple(range(len(self.storage(vt))))

    def additive(self, vt: VarType) -> tuple:
        """Per tangent component, the storage components it moves by x + d (None: not
        additive)."""
        return tuple((k,) for k in range(vt.tangent))

    def stopping_increment(self, vt: VarType, x: list, g: list, project=None) -> list:
        """Ceres' gradient-tolerance quantity (its `gradient_max_norm` is the max of its
        magnitudes) of the rows `x` (storage columns) at the unscaled gradient `g`
        (tangent columns), one entry per tangent component: x - P(Plus(x, -g)) at the
        type's step components (`step_components`), P the bounds' projection `project`
        (storage columns to storage columns; None: unbounded). Unbounded, a type whose
        every tangent component is additive (`additive`) returns `g`'s own columns:
        x - (x - g) is g, exactly (Ceres rounds it to the ulp of x)."""
        if project is None and all(c is not None for c in self.additive(vt)):
            return list(g)
        y = self.retract(vt, x, [-v for v in g])
        if project is not None:
            y = project(y)
        return [x[i] - y[i] for i in self.step_components(vt)]


def _skew(k):
    return [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]]


def _tr(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def eye_plus_hat(w):
    """I + hat(w): exp(hat(w)) to first order."""
    return [[1.0, -w[2], w[1]], [w[2], 1.0, -w[0]], [-w[1], w[0], 1.0]]


def eye_minus_hat(w):
    """I - hat(w): exp(-hat(w)) to first order."""
    return [[1.0, w[2], -w[1]], [-w[2], 1.0, w[0]], [w[1], -w[0], 1.0]]


def so3_exp(dr: list) -> list:
    """Exp(hat(dr)) as rows (gluefactory's so3exp_map: Rodrigues, with I + hat(dr) below
    theta = 1e-7)."""
    theta = sqrt(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2])
    small = lt(theta, 1e-7)
    div = where(small, 1.0, theta)
    W = _skew([x / div for x in dr])
    WW = matmul(W, W)
    s, c1 = sin(theta), 1.0 - cos(theta)
    return [
        [
            (1.0 if i == j else 0.0)
            + where(small, W[i][j], W[i][j] * s + WW[i][j] * c1)
            for j in range(3)
        ]
        for i in range(3)
    ]


def so3_log(Rm: list) -> list:
    """vee(Log(R)) of a rotation (rows), theta in [0, pi], from
    v = vee(R - R^T) / 2 = sin(theta) a, s = |v| and c = (tr R - 1) / 2 = cos(theta);
    exact to rounding at every angle:
      c >= 0 (theta <= pi / 2): theta = 2 atan(s / (1 + c)) (the half-angle form, no
        acos) times the axis v / s (v itself below s = 1e-12);
      c < 0 (towards pi, where s -> 0 carries no axis): the axis from the symmetric part
        B = (R + R^T) / 2 - c I = (1 - c) a a^T -- its column of the largest diagonal,
        normalised, signed along v (at theta = pi, v = 0: either sign is the log) -- and
        theta = pi - atan(s / -c).
    The trace chooses the branch. Both are evaluated (`where` selects, also eagerly on
    Python floats), so every divisor the unselected branch would zero is guarded:
    1 + c rounds to 0 (or below) towards pi, s is 0 at 0 and at pi."""
    v = [
        (Rm[2][1] - Rm[1][2]) * 0.5,
        (Rm[0][2] - Rm[2][0]) * 0.5,
        (Rm[1][0] - Rm[0][1]) * 0.5,
    ]
    c = (Rm[0][0] + Rm[1][1] + Rm[2][2] - 1.0) * 0.5
    s = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    near = lt(c, 0.0)
    small = lt(s, 1e-12)
    f = where(
        small, 1.0, 2.0 * atan(s / where(near, 1.0, 1.0 + c)) / where(small, 1.0, s)
    )
    B = [
        [Rm[i][i] - c if i == j else (Rm[i][j] + Rm[j][i]) * 0.5 for j in range(3)]
        for i in range(3)
    ]
    p12 = ge(B[1][1], B[2][2])
    col = [where(p12, B[i][1], B[i][2]) for i in range(3)]
    p0 = ge(B[0][0], where(p12, B[1][1], B[2][2]))
    col = [where(p0, B[i][0], col[i]) for i in range(3)]
    n = where(near, sqrt(col[0] * col[0] + col[1] * col[1] + col[2] * col[2]), 1.0)
    a = [x / n for x in col]
    flip = lt(a[0] * v[0] + a[1] * v[1] + a[2] * v[2], 0.0)
    th = math.pi - atan(s / where(near, -c, 1.0))
    return [where(near, where(flip, -th, th) * a[i], v[i] * f) for i in range(3)]


def _rows(x: list) -> list:
    return [[x[3 * i + j] for j in range(3)] for i in range(3)]


def _flat(Rm: list, t: list) -> list:
    return [Rm[i][j] for i in range(3) for j in range(3)] + list(t)


def _se3_stopping(m, vt, x, g, project, right: bool) -> list:
    """An SE3's stopping increment (`Manifold.stopping_increment`) in its tangent
    coordinates: the rotation's g_w (no bound reaches it), the translation's projected
    increment x_t - P(Plus(x, -g))_t, rotated back to the camera frame (R^T) where a
    step moves t by R tau; unbounded, g."""
    if project is None:
        return list(g)
    y = project(m.retract(vt, x, [-v for v in g]))
    dt = sub_v(x[SE3_TRANSLATION], y[SE3_TRANSLATION])
    return list(g[:3]) + (matvec(_tr(_rows(x)), dt) if right else dt)


SE3_STORAGE = tuple(f"r{i}{j}" for i in range(3) for j in range(3)) + ("t0", "t1", "t2")
# its named fields SE3_ROTATION and SE3_TRANSLATION are prims' (relative_pose, below
# this module, reads them) its tangent: the rotation's w, then the translation's tau
SE3_TANGENT = ("rx", "ry", "rz", "tx", "ty", "tz")


@dataclass(frozen=True, slots=True)
class SE3Right(Manifold):
    """SE3<right_world_from_cam>: a world_from_cam row [R (9), t (3)], R <- R Exp(w), t
    <- t + R tau (the dense recipe's and the sparse recipe's default)."""

    identity = "dsolve.SE3Right"
    convention = "right_world_from_cam"
    step_side = "right"  # (R (I + [w]x), t + R tau) = (R, t) * (I + [w]x, tau)

    def storage(self, vt):
        return SE3_STORAGE

    def tangent_names(self, vt):
        return SE3_TANGENT

    def boundable(self, vt):
        return tuple(range(len(SE3_STORAGE)))[SE3_TRANSLATION]

    def additive(self, vt):
        return (None,) * 6  # t <- t + R tau: a rotated increment

    def perturb(self, vt, x, d):
        if d is None:
            return list(x)
        Rm, t = _rows(x), list(x[SE3_TRANSLATION])
        return _flat(matmul(Rm, eye_plus_hat(d[:3])), add_v(t, matvec(Rm, d[3:])))

    def retract(self, vt, x, d):
        """The 12 components of x retracted by d: R <- R0 so3_exp(w), t <- t0 + R0 tau
        (gluefactory's Pose.plus)."""
        dr, dt = d[:3], d[3:]
        Rd = so3_exp(dr)
        R0 = [[x[3 * i + j] for j in range(3)] for i in range(3)]
        Rm = matmul(R0, Rd)
        t = [
            t0 + (R0[i][0] * dt[0] + R0[i][1] * dt[1] + R0[i][2] * dt[2])
            for i, t0 in enumerate(x[SE3_TRANSLATION])
        ]
        return [Rm[i][j] for i in range(3) for j in range(3)] + t

    def local(self, vt, x, y):
        R0t = _tr(_rows(x))
        dt = [b - a for a, b in zip(x[SE3_TRANSLATION], y[SE3_TRANSLATION])]
        return so3_log(matmul(R0t, _rows(y))) + matvec(R0t, dt)

    def stopping_increment(self, vt, x, g, project=None):
        return _se3_stopping(self, vt, x, g, project, right=True)

    def scaled(self, x, x0, s):
        return list(x[:9]) + [x0[k] + s * (x[k] - x0[k]) for k in range(9, 12)]

    # the forms factors write (first order, each with its factor's cuts)
    @staticmethod
    def transfer(Rm, t, ray, a, d_host, d_tgt):
        """X = target_from_host applied to the host point ray / a, scaled by a
        (homogeneous: X = R ray + a t), after RIGHT perturbations of both world_from_cam
        poses (to first order R_th' = exp(-w_t) R_th exp(w_h), t_th' = exp(-w_t) (t_th +
        R_th tau_h - tau_t)), in the order a linearization wants:
            u = exp(w_h) ray,   Y = R u + a (t + R tau_h - tau_t),   X = exp(-w_t) Y
        with a chain-rule cut at u, Y and X (so dr/dX, dr/dY = dr/dX and dr/du = dr/dX R
        are shared by every column)."""
        u = matvec(eye_plus_hat(d_host[:3]), ray) if d_host is not None else ray
        u = cut(u)
        tt = t
        if d_host is not None:
            tt = add_v(tt, matvec(Rm, d_host[3:]))
        if d_tgt is not None:
            tt = sub_v(tt, d_tgt[3:])
        Y = cut(add_v(matvec(Rm, u), scale_v(a, tt)))
        X = matvec(eye_minus_hat(d_tgt[:3]), Y) if d_tgt is not None else Y
        return cut(X)

    @staticmethod
    def adjoint(Rm, t):
        """A of the relation `transfer`'s two right perturbations obey on SO(3): the
        rows' derivative along the host's step is the target's times A at the relative
        pose (Rm, t) = target_from_host, A = -[[R, 0], [[t]x R, R]] (rows: the target's
        tangent, columns: the host's; `compiler.plan.relation` proves it per factor).
        Values of any ring, the integer 0 a structural zero."""
        tR = [
            [
                t[(i + 1) % 3] * Rm[(i + 2) % 3][j]
                - t[(i + 2) % 3] * Rm[(i + 1) % 3][j]
                for j in range(3)
            ]
            for i in range(3)
        ]
        top = [[-Rm[i][j] for j in range(3)] + [0, 0, 0] for i in range(3)]
        return top + [[-x for x in tR[i]] + [-x for x in Rm[i]] for i in range(3)]

    @staticmethod
    def premise(Rm):
        """What `adjoint` needs of the relative pose's R, as values that vanish on
        O(3): R^T R - I's upper triangle (values of any ring). A kernel that recovers
        through `adjoint` refuses a view whose values stay off zero."""
        cell = [
            [
                sum((Rm[k][i] * Rm[k][j] for k in (1, 2)), Rm[0][i] * Rm[0][j])
                for j in range(3)
            ]
            for i in range(3)
        ]
        return [
            cell[i][j] - 1 if i == j else cell[i][j]
            for i in range(3)
            for j in range(i, 3)
        ]

    @staticmethod
    def to_frame(Y, d, lever=None):
        """The camera-frame point after the pose's perturbation, from its value Y = R^T
        (X - t) at d = 0: X_c = Exp(-w) (Y - tau). `lever`: unused (the left
        convention's)."""
        Y = sub_v(Y, d[3:6])
        return matvec(eye_minus_hat(d[0:3]), Y)


@dataclass(frozen=True, slots=True)
class SE3Left(Manifold):
    """SE3<left_cam_from_world>: a cam_from_world row [R (9), t (3)] (COLMAP's
    direction), perturbed on the left, R <- Exp(w) R, t <- t + tau: the side Ceres'
    quaternion manifold perturbs COLMAP's rotation on, with a Euclidean translation (the
    pycolmap drop-in). The step w turns by |w|, while Ceres' quaternion delta turns by
    twice its norm: the same rotation is w here, w / 2 there."""

    identity = "dsolve.SE3Left"
    convention = "left_cam_from_world"

    def storage(self, vt):
        return SE3_STORAGE

    def tangent_names(self, vt):
        return SE3_TANGENT

    def boundable(self, vt):
        return tuple(range(len(SE3_STORAGE)))[SE3_TRANSLATION]

    def additive(self, vt):
        return (None,) * 3 + tuple((c,) for c in self.boundable(vt))

    def perturb(self, vt, x, d):
        if d is None:
            return list(x)
        Rm, t = _rows(x), list(x[SE3_TRANSLATION])
        return _flat(matmul(eye_plus_hat(d[:3]), Rm), add_v(t, d[3:]))

    def retract(self, vt, x, d):
        """R <- Exp(dr) R0, t <- t0 + dt (the same exponential as the right
        convention's, `so3_exp`)."""
        dr, dt = d[:3], d[3:]
        Rd = so3_exp(dr)
        R0 = [[x[3 * i + j] for j in range(3)] for i in range(3)]
        Rm = matmul(Rd, R0)
        t = [a + b for a, b in zip(x[SE3_TRANSLATION], dt)]
        return [Rm[i][j] for i in range(3) for j in range(3)] + t

    def local(self, vt, x, y):
        return so3_log(matmul(_rows(y), _tr(_rows(x)))) + [
            b - a for a, b in zip(x[SE3_TRANSLATION], y[SE3_TRANSLATION])
        ]

    def stopping_increment(self, vt, x, g, project=None):
        return _se3_stopping(self, vt, x, g, project, right=False)

    def scaled(self, x, x0, s):
        """R kept; the centre c = -R^T t moves to c0 + s (c - c0)."""
        m, m0 = (matvec(_tr(_rows(r)), r[SE3_TRANSLATION]) for r in (x, x0))
        return list(x[:9]) + matvec(_rows(x), [b + s * (a - b) for a, b in zip(m, m0)])

    @staticmethod
    def to_frame(Y, d, lever):
        """The camera-frame point after the pose's perturbation, from its value Y = R_cw
        X + t_cw at d = 0 and the lever W = R_cw X: X_c = Exp(w) R_cw X + t_cw + tau = Y
        + hat(w) W + tau, to first order."""
        return add_v(add_v(Y, matvec(hat(d[0:3]), lever)), d[3:6])


_EUCLID_NAMES = {
    "InvDepth": ("alpha",),
    "LogScale": ("log_scale",),
    "Scale": ("scale",),
}


@dataclass(frozen=True, slots=True)
class Euclidean(Manifold):
    """R(n), InvDepth, LogScale and Scale: x + d; retraction does not project bounds."""

    identity = "dsolve.Euclidean"

    def storage(self, vt):
        if vt.kind == "R":
            return tuple(f"x{i}" for i in range(vt.tangent))
        return _EUCLID_NAMES[vt.kind]

    def perturb(self, vt, x, d):
        return x if d is None else [a + b for a, b in zip(x, d)]

    def retract(self, vt, x, d):
        return [a + b for a, b in zip(x, d)]

    def local(self, vt, x, y):
        return [b - a for a, b in zip(x, y)]

    def stopping_increment(self, vt, x, g, project=None):
        """x - P(x - g) (Plus(x, -g) is x - g: the same bits as x + (-g)); unbounded,
        g."""
        if project is None:
            return list(g)
        return sub_v(x, project(sub_v(x, g)))

    @staticmethod
    def mapped(y, A, d):
        """A (x + d) from y = A x, for a linear map A of an R(3) variable: y + A d (a
        factor that cuts after A)."""
        return add_v(y, matvec(A, d))


@dataclass(frozen=True, slots=True)
class LogChart(Manifold):
    """LogInvDepth: alpha exp(d) exactly; to first order (what a factor differentiates
    at d = 0) alpha + alpha d."""

    identity = "dsolve.LogChart"

    def storage(self, vt):
        return ("alpha",)

    def perturb(self, vt, x, d):
        return x if d is None else [a + a * b for a, b in zip(x, d)]

    def retract(self, vt, x, d):
        return [a * exp(b) for a, b in zip(x, d)]

    def additive(self, vt):
        return (None,)  # alpha <- alpha exp(d): a scaled increment

    def local(self, vt, x, y):
        return [log(b / a) for a, b in zip(x, y)]


# by the chart tag a VarType records
SE3_OPS = {m.convention: m for m in (SE3Right(), SE3Left())}
EUCLIDEAN_KINDS = ("R", "InvDepth", "LogScale", "Scale")  # the kinds retracted as x + d
LIE_KINDS = ("SE3", "LogInvDepth")  # the kinds retracted by their own expression
_EUCLIDEAN = Euclidean()
# ops_of's table: every kind but SE3 (whose manifold is its convention's, SE3_OPS) ->
# its manifold
KIND_OPS = {
    "R": _EUCLIDEAN,
    **{k: _EUCLIDEAN for k in _EUCLID_NAMES},
    "LogInvDepth": LogChart(),
}
MANIFOLD_KINDS = ("SE3",) + tuple(KIND_OPS)  # the kinds ops_of dispatches


def mismatch(declared: VarType, family: VarType) -> Optional[str]:
    """Why a factor's variable of type `declared` cannot bind a family of type `family`
    (None: it can): another kind, another SE3 convention (the perturbation the factor
    writes is the convention's), another R(n) width, another camera type (its model
    object and its free set: the factor projects through that model and perturbs its
    free parameters, in order; two models of one name are two types)."""
    if declared.kind != family.kind:
        return f"a {family.tag()} family for a {declared.tag()} variable"
    if declared.kind == "SE3" and declared.convention != family.convention:
        return (
            f"an SE3<{family.convention}> family for a variable whose perturbation is "
            f"SE3<{declared.convention}>'s (the convention chooses the tangent)"
        )
    if declared.kind == "R" and declared.tangent != family.tangent:
        return f"a {family.tag()} family for a {declared.tag()} variable"
    if declared.kind == "Camera" and declared != family:
        return (
            f"a {family.tag()} family for a {declared.tag()} variable (a camera's "
            "model and free set are the "
            "factor's: its projection and the parameters its tangent moves)"
        )
    return None


def has_manifold(vt: VarType) -> bool:
    """Whether the variable type supplies manifold operations through its `ops`
    property."""
    try:
        ops_of(vt)
    except ValueError:
        return False
    return True


def ops_of(vt: VarType) -> Manifold:
    """The variable type's manifold, including operations supplied by subclasses."""
    return vt.ops


def _registered_ops(vt: VarType) -> Manifold:
    """Default operations by kind and SE3 convention; subclasses may override
    `VarType.ops`."""
    if vt.kind == "SE3":
        ops = SE3_OPS.get(vt.convention)
        if ops is None:
            raise ValueError(
                f"SE3 convention {vt.convention!r}: one of {sorted(SE3_OPS)}"
            )
        return ops
    ops = KIND_OPS.get(vt.kind)
    if ops is None:
        raise ValueError(
            f"variable type {vt.tag()}: no manifold (kinds {MANIFOLD_KINDS})"
        )
    return ops


__all__ = [
    "VarType",
    "SE3",
    "SE3_CONVENTIONS",
    "R",
    "InvDepth",
    "LogInvDepth",
    "LogScale",
    "Scale",
    "Manifold",
    "SE3Right",
    "SE3Left",
    "Euclidean",
    "LogChart",
    "SE3_OPS",
    "SE3_STORAGE",
    "SE3_ROTATION",
    "SE3_TRANSLATION",
    "SE3_TANGENT",
    "EUCLIDEAN_KINDS",
    "LIE_KINDS",
    "KIND_OPS",
    "MANIFOLD_KINDS",
    "ops_of",
    "has_manifold",
    "mismatch",
    "so3_exp",
    "so3_log",
    "eye_plus_hat",
    "eye_minus_hat",
]
