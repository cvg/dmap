# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The mathematical settings of dense bundle adjustment."""

import math
from dataclasses import dataclass, replace

import numpy as np

from dsolve.cameras import Camera
from dsolve.errors import refuse_setting
from dsolve.factors import CappedCauchyLoss, CauchyLoss, Loss, Pixels, reprojection
from dsolve.factors.loss import Runtime
from dsolve.factors.objectives.reprojection import Reprojection
from dsolve.problem import Gauge, Phase
from dsolve.solver import TrustRegion

POSE = "pose"  # the SE3 family the gauge holds (`dense_ba`'s variable name)
CAMERA = "camera"  # the camera family the phases hold components of

# The depth prior's loss: Cauchy in log-depth, a = 0.3 (a^2 = 0.09). An invalid prior
# row (a depth or a target below 1e-6) leaves the merit.
PRIOR_LOSS = CauchyLoss(a=0.3, invalid="zero")


@dataclass(frozen=True)
class Prior:
    """The log-depth prior on every landmark against the feed-forward depth."""

    weight: float = 1.0  # multiplier for depth_conf
    loss: Loss = PRIOR_LOSS
    # a free per-view log-scale: the prior constrains each depth map's shape, not scale
    free_scale: bool = True


def trust_region(
    *,
    max_trust_region_radius: float,
    landmark_damping: float,
    max_num_iterations: int = 20,
) -> TrustRegion:
    """The dense solves' Ceres options, every field written out: Ceres' Solver::Options
    defaults except max_num_iterations (20), function_tolerance 0 (no stop on a small
    relative cost decrease), the profile's max radius and landmark damping, and no
    projected line search (refused on dense anchored-depth stars)."""
    return TrustRegion(
        max_num_iterations=max_num_iterations,
        function_tolerance=0.0,
        gradient_tolerance=1e-10,
        parameter_tolerance=1e-8,
        initial_trust_region_radius=1e4,
        max_trust_region_radius=max_trust_region_radius,
        min_trust_region_radius=1e-32,
        min_relative_decrease=1e-3,
        min_lm_diagonal=1e-6,
        max_lm_diagonal=1e32,
        max_num_consecutive_invalid_steps=5,
        jacobi_scaling=True,
        landmark_damping=landmark_damping,
        use_projected_line_search=False,
        line_search_sufficient_function_decrease=1e-4,
        max_line_search_step_contraction=1e-3,
        min_line_search_step_contraction=0.6,
        max_num_line_search_step_size_iterations=20,
        min_line_search_step_size=1e-9,
        scope="global",
    )


# The reprojection of every preset: a source depth above 1e-3, a target depth above the
# cheirality epsilon 1e-4, and the visibility test on (an observation outside the target
# image's [0, W] x [0, H] is invalid).
REPROJECTION = reprojection(min_depth=1e-3, front_eps=1e-4, validity="image")
# The reprojection loss: Cauchy a = 2 px (a^2 = 4 px^2). An invalid observation costs
# the ceiling rho(25 a^2), with no linearisation weight. Valid rows are not capped.
CAUCHY_2PX = CauchyLoss(a=Pixels(2.0), invalid="ceiling")


def GNC(scale=0.5, caps=(10, 5), pilot=2.0, iterations=(20, 20, 40)):
    """Graduated non-convexity in pixels as (loss, phases): a Cauchy pilot of `pilot`
    without a cap, then Cauchy of `scale` capped at each of `caps`. `iterations` is
    one count for every phase, or one per phase, the pilot's first. Each later phase
    starts a fresh solve at the previous solution. Set the solver's iteration cap to
    their total, or use `Options.gnc()`."""
    stages = ((pilot, math.inf), *((scale, c) for c in caps))
    if isinstance(iterations, int):
        iterations = (iterations,) * len(stages)
    if len(iterations) != len(stages):
        raise refuse_setting(
            "dense.GNC",
            f"iterations {iterations!r}",
            f"{len(iterations)} counts for {len(stages)} phases",
            "give one count, or one per phase: the pilot's, then each cap's",
        )
    loss = CappedCauchyLoss(
        Pixels(Runtime("scale", pilot)),
        Pixels(Runtime("cap", math.inf)),
        invalid="ceiling",
    )
    return loss, tuple(
        Phase(n, values={"scale": a, "cap": c}, restart=i > 0)
        for i, (n, (a, c)) in enumerate(zip(iterations, stages, strict=True))
    )


@dataclass(frozen=True)
class Options:
    """Camera model, objective and optimization settings.

    Use the default single-stage Cauchy loss at 2 px or call `Options.gnc()`
    to set the robust schedule.
    `hold_views` is a (V,) mask of views whose poses stay at their start, and
    `hold_poses_and_cameras` holds every pose and camera."""

    camera: Camera = Camera("PINHOLE", free=("f",))  # noqa: RUF009
    loss: Loss = CAUCHY_2PX
    depth_prior: Prior | None = Prior()
    solver: TrustRegion = trust_region(  # noqa: RUF009
        max_trust_region_radius=1e16, landmark_damping=0.0
    )
    gauge: Gauge = Gauge("first_frame_scale", POSE)  # noqa: RUF009
    phases: tuple = ()
    reprojection: Reprojection = REPROJECTION
    per_view_norm: bool = True
    hold_poses_and_cameras: bool = False
    log_inverse_depth: bool = False
    hold_views: tuple | None = None

    def __post_init__(self):
        if self.hold_views is not None:  # (hashable, as every other setting)
            held = tuple(bool(h) for h in np.asarray(self.hold_views, bool).ravel())
            object.__setattr__(self, "hold_views", held)
        validate(self, self.owner())

    def owner(self) -> str:
        """What a refusal of these options names."""
        return "dense.Options"

    @classmethod
    def gnc(cls, **settings):
        """The options with `GNC()`'s loss and phases, and without a `solver` the
        default one capped at their total. `settings` are the other fields: a solver
        given keeps its cap, refused at declaration when below the phases' total."""
        loss, phases = GNC()
        budget = sum(p.iterations for p in phases)
        solver = settings.pop("solver", replace(cls.solver, max_num_iterations=budget))
        return cls(loss=loss, phases=phases, solver=solver, **settings)


def validate(options, where):
    """Check the mathematical fields and name their owner in refusals."""
    if not isinstance(options.camera, Camera):
        raise TypeError(f"{where}: camera {options.camera!r} is not a dsolve.Camera")
    if options.loss.unit != "pixels":
        raise refuse_setting(
            where,
            f"reprojection loss {options.loss}",
            "a reprojection loss with a in Pixels",
            "set the loss scale a in Pixels",
        )
    if options.gauge.family not in (POSE, "frame", None):
        raise refuse_setting(
            where,
            f"gauge on {options.gauge.family!r}",
            f"unknown gauge family {options.gauge.family!r}",
            f"set Gauge(family={POSE!r})",
        )
    if options.phases:
        if not all(isinstance(ph, Phase) for ph in options.phases):
            raise refuse_setting(
                where,
                f"phases {options.phases!r}",
                "phases are dsolve.Phase",
                "pass dsolve.Phase objects",
            )
        if (
            sum(ph.iterations for ph in options.phases)
            != options.solver.max_num_iterations
        ):
            raise refuse_setting(
                where,
                f"phases of {[ph.iterations for ph in options.phases]} iterations",
                f"phases do not add up to {options.solver.max_num_iterations}",
                "make the phases' iterations sum to the solver's max_num_iterations",
            )
        held = {n for ph in options.phases for n in ph.held(CAMERA)}
        if not held <= set(options.camera.free):
            raise refuse_setting(
                where,
                f"phases hold {sorted(held - set(options.camera.free))}",
                "not free",
                "hold only the camera's free parameters",
            )
