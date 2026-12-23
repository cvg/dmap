# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Solve a scene's saved matches again, with the configured loss or GNC.

Write the matches of a run with `python benchmarks/run.py ... --bundles bundles/`, then:

    python examples/solve_bundle.py bundles/door --config benchmarks/configs/eth3d.yaml
    python examples/solve_bundle.py bundles/door --gnc
    python examples/solve_bundle.py bundles/door --device cpu

`--gnc` continues the initial solve as `--set ba.loss=gnc` does. The CPU solves in
double precision and is slow on a full scene, but needs no card.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from dmap.ba import (
    DenseSolver,
    bundle_inputs,
    gnc_preset,
    read_bundle,
    warm_start,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.config import load


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "bundle", help="a folder written by python benchmarks/run.py --bundles"
    )
    ap.add_argument(
        "--config", type=Path, default=Path("benchmarks/configs/eth3d.yaml")
    )
    ap.add_argument("--gnc", action="store_true", help="continue with GNC")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    preset = load(a.config).pipeline.ba
    inputs = bundle_inputs(read_bundle(a.bundle), preset)
    print(f"{inputs.n_views} views, {len(inputs.match_uv)} matches")
    result = DenseSolver(preset, device=a.device).solve(inputs)
    print(result.solution.summary.brief_report())
    if a.gnc:
        # Cauchy 0.5 px, capped at 10 and then 5 px, from the first solve and at its
        # readout time
        gnc = DenseSolver(gnc_preset(preset), device=a.device)
        result = gnc.solve(warm_start(inputs, result), tau=result.tau)
        print(result.solution.summary.brief_report())

    # One row per view: the camera-to-world rotation (9 numbers), then the centre.
    poses = result.solution["pose"].detach().double().cpu().numpy().reshape(-1, 12)
    for name, row in zip(inputs.names, poses):
        print(name, np.round(row[9:], 4))


if __name__ == "__main__":
    main()
