# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Dense BA camera, loss, trust region and optional readout search settings."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Real

from dsolve import Camera, Gauge, Phase, Refusal, Refused, dense
from dsolve.factors import CauchyLoss, Loss, Pixels


@dataclass(frozen=True)
class RollingShutterSearch:
    """The readout-time search: every candidate tau is a full solve from the same
    initialization; the lowest final robust merit wins. The walk solves taus[0] and
    taus[1]; if taus[1] is better, step by `step` while the merit keeps falling,
    never beyond `max_tau`. Refused at construction unless the seeds are finite and
    ordered within the cap (taus[0] < taus[1] <= max_tau, max_tau finite) and `step` is
    finite and positive."""

    taus: tuple = (0.0, 0.025)  # s
    step: float = 0.01  # s
    max_tau: float = 0.065  # s

    def __post_init__(self):
        def finite(x) -> bool:
            return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)

        if not finite(self.max_tau):
            raise Refused(
                [
                    Refusal(
                        "setting",
                        "RollingShutterSearch.max_tau",
                        repr(self.max_tau),
                        "the walk's cap is a finite tau",
                        "set max_tau to a finite readout time in seconds",
                    )
                ]
            )
        if not (finite(self.step) and self.step > 0):
            raise Refused(
                [
                    Refusal(
                        "setting",
                        "RollingShutterSearch.step",
                        repr(self.step),
                        "the walk steps tau up by a finite positive amount",
                        "set step > 0, in seconds",
                    )
                ]
            )
        taus = tuple(self.taus) if isinstance(self.taus, (tuple, list)) else ()
        if not (
            len(taus) == 2
            and all(finite(t) for t in taus)
            and taus[0] < taus[1] <= self.max_tau
        ):
            raise Refused(
                [
                    Refusal(
                        "setting",
                        "RollingShutterSearch.taus",
                        f"{self.taus!r} under max_tau {self.max_tau!r}",
                        "the two seeds are solved unconditionally: finite, ordered, "
                        "within the cap",
                        "set taus=(off, start) with off < start <= max_tau",
                    )
                ]
            )

    def candidates(self):
        """The finite walk, including candidates skipped after a cost increase."""
        values = [float(t) for t in self.taus]
        while values[-1] + self.step <= self.max_tau + 1e-9:
            next_tau = round(values[-1] + self.step, 5)
            if next_tau > self.max_tau:
                break
            if next_tau <= values[-1]:
                raise Refused(
                    [
                        Refusal(
                            "setting",
                            "RollingShutterSearch.step",
                            repr(self.step),
                            "a step advancing tau at five decimal places",
                            "increase the step",
                        )
                    ]
                )
            values.append(next_tau)
        return tuple(values)


CAUCHY_2PX = dense.Options.loss
# The trivial loss keeps the 2 px scale for its ceiling only (25 a^2 = 100 px^2); its
# valid rows do not read a.
TRIVIAL_2PX = Loss("trivial", Pixels(2.0), invalid="ceiling")


@dataclass(frozen=True, kw_only=True)
class DensePreset(dense.Options):
    """The solver's options and how its inputs are made. Messages use the name."""

    name: str
    min_certainty: float = 0.05  # a certainty not above it is zeroed
    rolling_shutter: RollingShutterSearch | None = None

    def owner(self) -> str:
        return f"preset {self.name}"

    @property
    def camera_model(self) -> str:
        return self.camera.model


def two_phases(free: tuple) -> tuple:
    """The phases of a preset that refines the principal point or a distortion: 5
    iterations with the principal point held when it is free, then 15 with every free
    parameter. The split is there even when nothing is held, because every phase starts
    its own Jacobi scaling; the radius is widened at the boundary only where the second
    phase frees the principal point (`Phase`)."""
    return (Phase(5, {"camera": ("cx", "cy")} if "cx" in free else ()), Phase(15))


# The presets' two solver settings: the gauge, and the trust region's max radius and
# landmark damping. The first pose and the scale held, no landmark damping (one focal or
# frozen cameras: one phase).
FIRST_FRAME_SCALE_HELD = {
    "gauge": dense.Options.gauge,
    "solver": dense.Options.solver,
}
# The first pose held, landmark damping 1e-4 (a refined principal point or distortion:
# `two_phases`).
FIRST_FRAME_HELD = {
    "gauge": Gauge("first_frame", "pose"),
    "solver": dense.trust_region(max_trust_region_radius=1e16, landmark_damping=1e-4),
}


def options(
    name,
    model,
    free,
    *,
    first_pose_only,
    damping,
    iterations,
    scale_px,
    rolling_shutter=None,
):
    """Camera and solver settings with an optional readout search."""
    profile = FIRST_FRAME_HELD if first_pose_only else FIRST_FRAME_SCALE_HELD
    phases = ()
    if set(free) - {"f", "fx", "fy"}:
        if iterations < 2:
            raise ValueError("two-phase calibration needs at least two iterations")
        pilot = min(5, iterations - 1)
        phases = (
            Phase(pilot, {"camera": ("cx", "cy")} if "cx" in free else ()),
            Phase(iterations - pilot),
        )
    return DensePreset(
        name=name,
        camera=Camera(model, free=free),
        phases=phases,
        gauge=profile["gauge"],
        solver=replace(
            profile["solver"], max_num_iterations=iterations, landmark_damping=damping
        ),
        loss=CauchyLoss(a=Pixels(scale_px), invalid="ceiling"),
        rolling_shutter=rolling_shutter,
    )


def frozen_depth_options(model: str = "PINHOLE") -> DensePreset:
    """Hold poses and cameras fixed for the depth solve before fusion."""
    # the depths alone, before fusion: cameras, poses and prior scales held, log
    # inverse depth, one trust region per landmark, 40 iterations, the Cauchy merit
    # capped at its ceiling. The held camera is declared with f free: an empty free
    # set changes the arithmetic
    return DensePreset(
        name="frozen",
        camera=Camera(model, free=("f",)),
        loss=CauchyLoss(a=Pixels(2.0), invalid="ceiling", merit_cap="ceiling"),
        depth_prior=dense.Prior(free_scale=False),
        solver=replace(
            FIRST_FRAME_SCALE_HELD["solver"], max_num_iterations=40, scope="landmark"
        ),
        gauge=Gauge("none"),
        hold_poses_and_cameras=True,
        log_inverse_depth=True,
    )


PRESETS = {
    "frozen": frozen_depth_options(),
}


def frozen_preset(model: str = "PINHOLE") -> DensePreset:
    """The frozen-pose depth solve for cameras of `model` (a `dsolve.cameras` name)."""
    return frozen_depth_options(model)


def preset(name: str) -> DensePreset:
    """The preset named `name` (one of `PRESETS`)."""
    if name not in PRESETS:
        raise Refused(
            [
                Refusal(
                    "setting",
                    "dense-BA preset",
                    repr(name),
                    "unknown dense-BA preset",
                    f"choose one of {sorted(PRESETS)}",
                )
            ]
        )
    return PRESETS[name]
