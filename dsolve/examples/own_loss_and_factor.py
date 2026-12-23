# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""An own robust loss on the matches and an own factor: measured depths for some pixels.

python examples/own_loss_and_factor.py [--device cuda]
"""

import argparse
from dataclasses import dataclass

import dsolve
import numpy as np
from dense_ba import make_scene
from dsolve import dense, expr, factors, geometry


@dataclass(frozen=True)
class GemanMcClure(factors.Loss):
    """rho(s) = a^2 s / (a^2 + s) of the squared residual norm s."""

    kind = "geman_mcclure"
    curved = False  # rho is concave

    @staticmethod
    def rho(s, a, b):
        a2 = a * a
        inverse = 1.0 / (a2 + s)
        first = a2 * a2 * inverse * inverse
        return a2 * s * inverse, first, -2.0 * first * inverse


@dataclass(frozen=True)
class MeasuredDepth(factors.Objective):
    """The relative error of a solved depth: 1 - measured / depth."""

    name = "measured_depth"
    landmarks = (geometry.AnchoredDepth,)  # the unknown it observes
    roles = ()  # it reads no pose, camera or scale
    data = (factors.Datum("measured"),)  # one number per row
    fp32_data = True  # single precision is enough for depths: the fast kernels

    def residual(self, x):
        inverse_depth = x.inverse_depth()  # at the step, which the solver moves
        (measured,) = x.data("measured")
        valid = expr.gt(measured, 0.0)
        error = 1.0 - inverse_depth * expr.where(valid, measured, 0.0)
        return factors.Residual((expr.where(valid, error, 0.0),), valid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    inputs, _, true_depth = make_scene()
    # Every seventh pixel has a measured depth. A zero marks "no measurement".
    measured = np.where(np.arange(len(true_depth)) % 7 == 0, true_depth, 0.0)

    loss = GemanMcClure(a=factors.Pixels(3.0), invalid="ceiling")
    # The measurements fix the overall scale, so the gauge holds only the first view.
    options = dense.Options(loss=loss, gauge=dsolve.Gauge("first_frame", "pose"))
    problem = dense.problem(inputs, options)
    problem.add(
        "measured_depth",
        MeasuredDepth(),
        problem.factors["reproj"].incidence.hosts_only(),  # one row per pixel
        refs={},
        data={"measured": measured},
        weight=100.0,
        loss=factors.HuberLoss(a=0.05, invalid="zero"),
    )
    solution = dsolve.solve(problem, device=parser.parse_args().device)
    print(solution.summary.brief_report())
    depth = 1.0 / solution.inverse_depth.cpu().numpy()
    print(f"median depth error {np.median(np.abs(depth - true_depth)):.4f}, no scaling")
