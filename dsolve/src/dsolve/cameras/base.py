# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""COLMAP camera parameters, projection, unprojection and mathematical validity."""

from __future__ import annotations

from dataclasses import dataclass

from dsolve.errors import Refusal, Refused
from dsolve.expr import gt, jacobian, le, recip_clamped


@dataclass(frozen=True)
class CameraModel:
    """A COLMAP camera model: parameter names in COLMAP order, the perspective
    projection of a point in the camera frame (homogeneous: any positive scale of X
    projects to the same pixel) and the unprojection of a pixel to the z = 1 ray.
    `project` returns the pixel and the "in front" predicate; the reciprocal of the
    depth is clamped at `eps` (`recip_clamped`); `eps=None` uses COLMAP's plain
    division, retaining a behind-camera projection while reporting its cheirality
    through the validity predicate.
    `unproject` returns the ray and the "valid" predicate: the unprojection's domain,
    the pixels it maps to a ray (Python's True where every pixel has one); outside it
    the ray is finite and meaningless. Override `unproject(uv, theta)` for a closed
    form. To control the iteration count and defer the predicate a model writes
    `_unproject(uv, theta, newton) -> (ray, domain)`, `domain` a callable building the
    predicate from the ray's own values, `newton` the step count of an iterative
    unprojection (a closed form ignores it). Step counts: `NEWTON` an iterative
    unprojection's converged one (`unproject` and its domain), `REFRESH_NEWTON` the
    dense refresh's host ray (the reprojection's: its host pixel unprojected at the host
    camera; RADIAL's inverse polynomial then 2 steps, every other iterative model its
    converged count) -- a numerical contract, stated by every caller of `ray`."""

    name: str
    params: tuple

    NEWTON = 0
    REFRESH_NEWTON = 0

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # A parent's shortcut assumes its projection formula.
        if "project" in vars(cls) and "move_ray" not in vars(cls):
            cls.move_ray = closed_move_ray

    def split(self, theta):
        return dict(zip(self.params, theta))

    def project(self, X, theta, eps):
        p = self.split(theta)
        iz = _rdepth(X[2], eps)
        fx, fy = _focals(p)
        return [fx * X[0] * iz + p["cx"], fy * X[1] * iz + p["cy"]], gt(
            X[2], 0.0 if eps is None else eps
        )

    def forward_domain(self, X, theta, eps):
        """The admitted forward branch at camera-frame X, in addition to cheirality
        and image validity. Models declare this capability by implementing the
        predicate in expressions; an unknown domain refuses the opt-in policy.
        `eps` has `project`'s reciprocal-depth semantics.
        """
        raise Refused(
            [
                Refusal(
                    "not_built",
                    f"camera {self.name!r} forward_domain",
                    "forward_domain=True",
                    "the camera has no declared forward projection domain",
                    "implement CameraModel.forward_domain or leave "
                    "forward_domain=False",
                )
            ]
        )

    def unproject(self, uv, theta):
        """(the z = 1 ray of the pixel uv, valid: uv lies in the unprojection's domain),
        an iterative unprojection after its converged `NEWTON` steps."""
        ray, domain = self._unproject(uv, theta, self.NEWTON)
        return ray, domain()

    def ray(self, uv, theta, newton: int):
        """The ray alone (no domain predicate: the graph's value numbering is kept), an
        iterative unprojection after `newton` steps: the caller states the count (the
        reprojection's host ray: `REFRESH_NEWTON`). It is the z = 1 ray (x, y, 1), as
        `unproject`'s, not the unit bearing of pycolmap's `cam_ray_from_img`."""
        if isinstance(newton, bool) or not isinstance(newton, int) or newton < 0:
            raise ValueError(
                f"{self.name}.ray: newton={newton!r}, a step count >= 0 "
                "(REFRESH_NEWTON for the "
                "reprojection's host ray, NEWTON for the converged unprojection)"
            )
        if type(self).unproject is not CameraModel.unproject:
            return self.unproject(uv, theta)[0]
        return self._unproject(uv, theta, newton)[0]

    def _unproject(self, uv, theta, newton):
        p = self.split(theta)
        fx, fy = _focals(p)
        return [(uv[0] - p["cx"]) / fx, (uv[1] - p["cy"]) / fy, 1.0], _everywhere

    def move_ray(self, ray, theta, theta1):
        """The host ray after the camera moves from `theta` to `theta1`, the pixel held
        fixed: the ray re-unprojected at `theta1` from the pixel `ray` projects to at
        `theta` (at delta = 0 the round trip folds to `ray`)."""
        p = self.split(theta)
        fx, fy = _focals(p)
        return self.ray(
            [ray[0] * fx + p["cx"], ray[1] * fy + p["cy"]], theta1, self.REFRESH_NEWTON
        )

    # ---- derived (no other file names a model's parameters) ----
    # closed form, Newton iteration, or implicit-function differentiation
    unprojection = "closed"
    # parameter -> (lo, hi), either None: the model's domain, strict at both ends
    bounds = {}
    # the lens family: within one, a distortion parameter's name means one thing, and a
    # model is another member with the parameters it lacks at 0 ("perspective": the
    # pinholes, SIMPLE_RADIAL, RADIAL, OPENCV; "fisheye": RADIAL_FISHEYE,
    # OPENCV_FISHEYE); a model that is no other one's (SIMPLE_EUCM, MEI) is a family of
    # its own
    family = "perspective"

    @property
    def pinhole_start(self) -> tuple:
        """The distortion values a pinhole starts the model at (where a feed-forward
        init starts it): zero distortion, the pinhole itself, for a model that contains
        it; a model that does not (a fisheye) names its approximation
        (`RadialFisheyeModel.PINHOLE_START`: the pinhole's Taylor start, not the same
        camera)."""
        return tuple(0.0 for _ in self.dist)

    def out_of_bounds(self, values: dict) -> list:
        """The parameters of `values` (name -> tensor) with an entry outside
        `bounds`."""
        return [
            p
            for p, (lo, hi) in self.bounds.items()
            if p in values
            and (
                (lo is not None and bool((values[p] <= lo).any()))
                or (hi is not None and bool((values[p] >= hi).any()))
            )
        ]

    @property
    def focal(self) -> tuple:
        """The focal parameters: ("f",) or ("fx", "fy")."""
        return ("f",) if "f" in self.params else ("fx", "fy")

    @property
    def dist(self) -> tuple:
        """The distortion parameters, in COLMAP order: every parameter beyond the focal
        and the principal point."""
        return tuple(p for p in self.params if p not in self.focal + ("cx", "cy"))


def closed_move_ray(model, ray, theta, theta1):
    """The host ray after the camera moves from `theta` to `theta1`, the pixel held, for
    a model with a closed-form unprojection: the pixel the ray projects to at `theta`,
    unprojected at `theta1` (closed form both ways)."""
    uv, _ = model.project([ray[0], ray[1], 1.0], theta, None)
    return model.ray(uv, theta1, model.REFRESH_NEWTON)


def implicit_move_ray(model, ray, theta, theta1):
    """The host ray after the camera moves from `theta` to `theta1`, the pixel held, for
    ANY model with a forward projection -- no unprojection needed: ONE Newton step of
    the projection from the data ray,
        ray1 = ray - J^-1 (P(ray; theta1) - P(ray; theta)),
            J = dP / d(ray_x, ray_y) at theta (`expr.jacobian`)
    At delta = 0 the bracket folds to 0, so the value is the data ray exactly, and the
    first derivative is the implicit-function rule's -J^-1 dP/dtheta1 (J^-1's own
    derivative multiplies the zero bracket): exactly what the linearization needs
    (RADIAL's `undistort` op is the same rule, hand-derived). The expression graph
    only."""
    x, y = ray[0], ray[1]
    uv0, J = jacobian(
        lambda r: model.project([r[0], r[1], 1.0], theta, None)[0], [x, y]
    )
    uv1, _ = model.project([x, y, 1.0], theta1, None)
    e0, e1 = uv1[0] - uv0[0], uv1[1] - uv0[1]
    det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
    return [
        x - (J[1][1] * e0 - J[0][1] * e1) / det,
        y - (J[0][0] * e1 - J[1][0] * e0) / det,
        1.0,
    ]


# a Newton unprojection's solution counts as one when it reproduces the pixel: |D(x) -
# m|^2 <= NEWTON_TOL^2 (1 + |m|^2) (m the distorted normalised pixel; fp32 rounding
# stays below it, a pixel past a lens's fold leaves 1e-2 and more)
NEWTON_TOL = 1e-5
# the fisheye models are the identity at r <= DBL_EPSILON (COLMAP:
# std::numeric_limits<double>::epsilon()), tested on the squared radius: r^2 <=
# DBL_EPSILON_SQ
DBL_EPSILON_SQ = 2.220446049250313e-16 * 2.220446049250313e-16


def _everywhere():
    return True


def _converged(e2, m2):
    """The Newton residual |D(x) - m|^2 = e2 within NEWTON_TOL of |m|^2 = m2."""
    return le(e2, (NEWTON_TOL * NEWTON_TOL) * (1.0 + m2))


def _rdepth(z, eps):
    return 1.0 / z if eps is None else recip_clamped(z, eps)


def _focals(p):
    if "f" in p:
        return p["f"], p["f"]
    return p["fx"], p["fy"]
