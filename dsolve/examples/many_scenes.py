# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Many scenes with one compiled class, and new matches on a prepared scene.

python examples/many_scenes.py [--device cuda]
"""

import argparse
import time

import dsolve
from dense_ba import make_scene
from dsolve import dense

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cpu")
device = parser.parse_args().device


def timed(label, function, *args, **options):
    start = time.perf_counter()
    result = function(*args, **options)
    print(f"{label:8s} {1000 * (time.perf_counter() - start):8.1f} ms")
    return result


# The class depends on the form of the problem. Any scene of that form will do.
first = dense.problem(make_scene()[0])
compiled = timed("compile", dsolve.compile, first, device=device)

# Scenes may differ in the number of views, pixels and edges, and in all values.
for views, rows, cols in ((4, 6, 8), (6, 9, 12), (9, 12, 16)):
    inputs, _, _ = make_scene(views, rows, cols, seed=views)
    scene = timed("prepare", compiled.prepare, dense.problem(inputs))
    with scene:
        solution = timed("solve", scene.solve)
        print(f"  {views} views: cost {solution.summary.final_cost:.4f}")

        # Same graph, new matches: load them and solve again from the loaded start.
        moved = inputs.match_uv + 0.25
        timed("load", scene.load, {"data": {("reproj", "uv"): moved}})
        solution = timed("solve", scene.solve)
        print(f"  moved matches: cost {solution.summary.final_cost:.4f}")

        # Continue from this solution instead of the first start.
        scene.load({"initial": solution.values})
        print(f"  continued: {scene.solve().summary.brief_report()}")
