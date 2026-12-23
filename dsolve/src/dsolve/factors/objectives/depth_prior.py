# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The log-depth prior: an anchored inverse depth against a feed-forward depth scaled by
its host image's log-scale.

Per landmark,
    r = -log(d_target) - s - log(alpha)      (MP-SfM's log-scaled depth error: log depth
                                             = log(d_target) + s)
with s the host image's log-scale and alpha the inverse depth. A target that is not
finite or not above 1e-6, or an alpha that is not finite or below 1e-6 (valid AT it: the
inverse depth's lower bound in the presets, which a step can reach), makes the
observation invalid; its inputs are sanitized before the logarithm and its residual
is 0. The weight (lambda * confidence) is the family's weight; a weight <= 0 contributes
nothing (the linearizer's rule). Its loss scale is unitless (a log-depth difference):
the dataset presets use CauchyLoss(a=0.3, invalid="zero").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from dsolve.expr import finite, ge, gt, land, log, where
from dsolve.geometry.landmarks import AnchoredDepth
from dsolve.geometry.manifolds import LogScale

from .base import Datum, Objective, Residual, Role

MIN = 1e-6  # a valid target depth is above it, a valid inverse depth at or above it


@dataclass(frozen=True)
class LogDepthPrior(Objective):
    """An anchored inverse depth against a feed-forward depth scaled by its host image's
    log-scale (module docstring); build it with `log_depth_prior()`."""

    name: ClassVar[str] = "log_depth_prior"
    roles: ClassVar[tuple] = (Role("scale", LogScale()),)
    data: ClassVar[tuple] = (Datum("target"),)
    landmarks: ClassVar[tuple] = (AnchoredDepth,)
    unit: ClassVar[None] = None
    fp32_data: ClassVar[bool] = True  # (log depths: fp32 resolves their differences)

    def check(self, where: str, refs: dict, incidence, out) -> None:
        super().check(where, refs, incidence, out)
        if refs["scale"].index.base != "host":
            out.add(
                "role",
                f"{where} ref 'scale'",
                f"an index on {refs['scale'].index.base!r}",
                "the log-scale is the landmark's host image's",
                "index it with obs.host",
            )

    def residual(self, x) -> Residual:
        lm_val, lm_tan = x.landmark()
        alpha = lm_val[0]
        a1 = x.landmark_kind.chart.perturb([alpha], lm_tan)[0]
        s1 = x.perturbed("scale")[0]
        (dh,) = x.data("target", 1)
        ok_d = land(finite(dh), gt(dh, MIN))
        ok_a = land(finite(alpha), ge(alpha, MIN))
        valid = land(ok_d, ok_a)
        target = -log(where(ok_d, dh, 1.0)) - s1
        r = where(valid, target - log(where(ok_a, a1, 1.0)), 0.0)
        return Residual((r,), valid, 1.0)


def log_depth_prior() -> LogDepthPrior:
    """The log-depth prior (module docstring) on `Star.hosts_only()`; ref scale
    (LogScale, by obs.host); data target (N,) the feed-forward depth."""
    return LogDepthPrior()


__all__ = ["LogDepthPrior", "log_depth_prior", "MIN"]
