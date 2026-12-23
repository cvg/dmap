# Dense bundle adjustment

Dense bundle adjustment refines camera poses, intrinsics and a depth for every matched pixel, so that each pixel lands on its matches in the other images.
This page explains the input arrays, the options and the result.

The code blocks of this page run in order, as one script, from the folder `examples/`. They start from the made-up scene of [examples/dense_ba.py](../examples/dense_ba.py):

```python
from dataclasses import replace

import dsolve
import numpy as np
from dense_ba import make_scene
from dsolve import Camera, CameraRows, Gauge, Phase, dense, factors

inputs, true_centre, true_depth = make_scene()
solution = dense.solve(inputs, device="cpu")
```

## Words used here

- A **view** is one image with its pose.
- A **landmark** is a pixel of one view whose depth is unknown. That view is its **host**.
- An **edge** (host, target) says that the landmarks of view `host` are matched into view `target`. Edges are directed: matching in both directions takes two edges.
- A **match** is the position in the target image where a landmark was found. Every landmark has one match for each edge of its host.
- The **certainty** of a match is its weight. A certainty of 0 switches a match off.

## The arrays

`dense.Inputs` takes these arrays. V is the number of views, C of cameras, P of parameters of the camera model, L of landmarks, E of edges and O of matches.

| Field | Shape, type | Content |
|---|---|---|
| `world_from_cam` | (V, 12) float64 | the rotation from camera to world, row by row (9 numbers), then the camera centre (3) in scene units |
| `camera_model` | text or a model | for example `"PINHOLE"`, the same for all cameras |
| `cameras` | `CameraRows(params, image_size)` | `params` (C, P) float64 in the order of the model, `image_size` (C, 2) float64 as (width, height) in pixels |
| `camera_of_view` | (V,) int64 | which camera row each view uses |
| `log_scale0` | (V,) float64 | optional, start of the depth scale of each view, as a natural logarithm. Left out, it is 0 |
| `host_of_pixel` | (L,) int64 | the host view of each landmark, in increasing order |
| `pixel_xy` | (L, 2) float64 | the landmark's pixel (x, y) in the host image |
| `depth0` | (L,) float64 | start of the depth, above 0, in scene units |
| `depth_ff` | (L,) float64 | a predicted depth for the depth prior, for example from a network. Only with a prior |
| `depth_conf` | (L,) float64 | confidence of the predicted depth, 0 or more. Only with a prior |
| `edges` | (E, 2) int64 | (host, target), sorted by host, without repeats |
| `match_uv` | (O, 2) float64 | the match (x, y) in the target image |
| `certainty` | (O,) float32 or float64 | weight of each match, 0 or more |

The per-landmark and per-match arrays may be NumPy arrays or PyTorch tensors. The tensors must all be on one device. The other arrays are NumPy arrays.

**The order of the matches** is the part that is easiest to get wrong. Matches run landmark by landmark, and within one landmark edge by edge. If view 0 has landmarks a and b and edges to views 1 and 2, the rows are (a, 1), (a, 2), (b, 1), (b, 2). Matchers usually give one array per image pair, which is the other way round. A wrong order has the right shape, so nothing can detect it. `dense.Inputs.from_maps` takes the maps as a matcher gives them and puts the rows into this order:

```python
maps = dense.Inputs.from_maps(
    world_from_cam=inputs.world_from_cam,
    camera_model="PINHOLE",
    cameras=inputs.cameras,
    camera_of_view=inputs.camera_of_view,
    edges=inputs.edges,  # (E, 2) in any order
    match_uv=np.zeros((len(inputs.edges), 9, 12, 2)),  # (E, H, W, 2) target pixels
    certainty=np.zeros((len(inputs.edges), 9, 12)),  # (E, H, W)
    pixel_xy=inputs.pixel_xy[:108].reshape(
        9, 12, 2
    ),  # (H, W, 2) the grid's host pixels
    depth0=np.ones((inputs.n_views, 9, 12)),  # (V, H, W) depth maps
)
assert maps.match_uv.shape == inputs.match_uv.shape
```

Every cell of a view with an edge becomes a landmark. `depth_ff` and `depth_conf` are (V, H, W) maps too. [examples/dense_ba.py](../examples/dense_ba.py) builds its scene this way.

Shapes, types, the order of hosts and edges, and the signs of the depths are checked. Match and certainty values are not read before the solve. Matches must be finite, also where the certainty is 0.

## Conventions

- **Pixels.** Coordinates are (x, y) in the original image. The top left corner of the image is (0, 0) and the centre of the first pixel is (0.5, 0.5), as in COLMAP. If your matcher counts the centre of the first pixel as (0, 0), add 0.5 to both coordinates of `pixel_xy` and `match_uv`. If it worked on a resized image, scale the coordinates back first.
- **Poses** map camera to world. The camera looks along +z, with x to the right and y down. COLMAP stores the opposite direction. Convert a rotation R and translation t of COLMAP with

```python
def from_colmap(R, t):
    return np.concatenate([R.T.ravel(), -R.T @ t])


assert np.allclose(from_colmap(np.eye(3), [1.0, 0.0, 0.0])[9:], [-1.0, 0.0, 0.0])
```

- **Depth** is the z coordinate in the host camera, not the distance along the ray. You give depths in `depth0` and `depth_ff`. The solver works with **inverse depth**, so `solution.inverse_depth` (also `solution["depth"]`) and the key `"depth"` of `Scene.load` hold 1 / depth. The name of the unknown stays `"depth"` because it is part of the compiled kernels.
- **Scale.** Depths and camera centres share one length unit, the scene unit.

## Cameras

`dense.Options(camera=Camera(model, free=...))` names the camera model and the parameters to refine. The model must be the one of the input rows. All other parameters stay at their input values.

| Model | Parameters |
|---|---|
| `SIMPLE_PINHOLE` | f, cx, cy |
| `PINHOLE` | fx, fy, cx, cy |
| `SIMPLE_RADIAL` | f, cx, cy, k1 |
| `RADIAL` | f, cx, cy, k1, k2 |
| `OPENCV` | fx, fy, cx, cy, k1, k2, p1, p2 |
| `OPENCV_FISHEYE` | fx, fy, cx, cy, k1, k2, k3, k4 |
| `RADIAL_FISHEYE` | f, cx, cy, k1, k2 |
| `SIMPLE_EUCM` | f, cx, cy, alpha, beta |
| `MEI` | f, cx, cy, xi |

Names and order are COLMAP's, except for the last two, which COLMAP does not have in this form. `SIMPLE_EUCM` is the enhanced unified camera model with one focal length, and `MEI` is the same model with beta = 1.

```python
# The default: one focal length step for fx and fy together.
tied = dense.Options(camera=Camera("PINHOLE", free=("f",)))
# fx and fy apart.
apart = dense.Options(camera=Camera("PINHOLE", free=("fx", "fy")))
# The principal point as well.
all_four = dense.Options(camera=Camera("PINHOLE", free=("fx", "fy", "cx", "cy")))
# Known intrinsics: nothing is refined.
known = dense.Options(camera=Camera("PINHOLE", free=()))
for options in (tied, apart, all_four, known):
    print(dense.solve(inputs, options, device="cpu")["camera"][0].tolist())
```

In this scene the camera moves mostly sideways, so fy on its own is poorly determined and comes out wrong. More free parameters are not always better.

On a model with fx and fy, `"f"` adds the same step to both. It keeps their difference, not their ratio.

**Distortion.** Pass a model with distortion parameters, start them at 0 or at a calibration, and name them in `free`:

```python
lens = replace(
    inputs,
    camera_model="SIMPLE_RADIAL",
    cameras=CameraRows(
        params=np.array([[480.0, 320.0, 240.0, 0.0]]),  # f, cx, cy, k1
        image_size=inputs.cameras.image_size,
    ),
)
options = dense.Options(camera=Camera("SIMPLE_RADIAL", free=("f", "k1")))
print(dense.solve(lens, options, device="cpu")["camera"][0].tolist())
```

**Sharing.** Views with the same entry in `camera_of_view` share one camera row, and all their matches refine it together. For one camera per view, give V rows and `camera_of_view=np.arange(V)`. Share whenever the images come from one camera at one zoom setting. A camera of its own for each view has much less evidence.

**Holding poses and cameras.** `dense.Options(hold_views=mask)` keeps the poses of the views where the mask is true. `dense.Options(hold_poses_and_cameras=True)` keeps all poses and all intrinsics and refines only depths and depth scales.

```python
hold = np.zeros(inputs.n_views, dtype=bool)
hold[[0, 3]] = True
partly_held = dense.solve(inputs, dense.Options(hold_views=hold), device="cpu")
assert np.array_equal(partly_held["pose"][3].numpy(), inputs.world_from_cam[3])
```

## What is minimised

The cost is half the sum of weight times loss over all matches and, with a depth prior, over all landmarks.

**Matches.** The residual of a match is the projected position minus the matched position, in pixels of the original image. Its weight is the certainty divided by the number of edges of the host, so a view with many edges does not count more than one with few. `dense.Options(per_view_norm=False)` uses the certainty alone.

**The loss** limits the influence of wrong matches. The default is a Cauchy loss with a scale of 2 pixels. Residuals well below the scale count as in plain least squares, and the pull of larger ones fades.

```python
tight = factors.CauchyLoss(a=factors.Pixels(1.0), invalid="ceiling")
robust = dense.solve(inputs, dense.Options(loss=tight), device="cpu")
```

The scale carries its unit, `Pixels`, because a bare number could mean pixels or squared pixels. `factors.HuberLoss` takes the same arguments, and you can [write your own](own-factors.md).

**Invalid matches.** A match is invalid when the solved geometry puts the landmark behind the target camera or outside the target image. Such a match has no useful derivative. `invalid="ceiling"` charges a fixed cost, the one of a residual of five times the scale. A step then cannot gain by pushing matches out of the image. `invalid="zero"` charges nothing.

**The depth prior** pulls each depth towards `depth_ff`. Its residual is log(depth) - log(depth_ff) - s, where s is the logarithm of an unknown depth scale of the view. The prior therefore keeps the shape of a predicted depth map and not its absolute scale. It carries pixels that have few or no good matches. Its weight is `Prior.weight * depth_conf`, and its own loss is Cauchy with a scale of 0.3 in log depth.

```python
stronger = dense.Options(depth_prior=dense.Prior(weight=5.0))
metric = dense.Options(depth_prior=dense.Prior(free_scale=False))  # trust the scale too
without = dense.Options(depth_prior=None)
for options in (stronger, metric, without):
    print(dense.solve(inputs, options, device="cpu").summary.final_cost)
```

Without a prior you may leave out `log_scale0`, `depth_ff` and `depth_conf`, and the solution has no `"log_scale"`.

**The gauge.** Matches alone do not fix where the scene lies, how it is turned, or how large it is. The **gauge** is the choice that fixes this.

| `gauge=` | Holds |
|---|---|
| `Gauge("first_frame_scale", "pose")`, the default | the first view, and one coordinate of the centre of the view that starts farthest from it, which fixes the scale |
| `Gauge("first_frame", "pose")` | the first view only. Use it when something else fixes the scale, such as measured depths |
| `Gauge("none")` | nothing. Use it when you hold poses yourself |

With the default, the scale of the result is the one of your start poses. Compare with a ground truth only after you align the two.

## The solver

The solver is a Levenberg-Marquardt trust region method. It follows Ceres Solver in its rules and in the names of its options. `dense.Options(solver=...)` takes a `dsolve.TrustRegion`. The dense default runs at most 20 iterations and does not stop on a small decrease of the cost.

```python
options = dense.Options()
longer = replace(options.solver, max_num_iterations=50, function_tolerance=1e-6)
long_solve = dense.solve(inputs, replace(options, solver=longer), device="cpu")
print(long_solve.summary.termination)
```

`dsolve.dense.trust_region(...)` builds the dense default with another iteration limit, largest radius and `landmark_damping`. The last one is 0 by default. It adds damping to every depth in proportion to its curvature, which holds back depths that jump.

**Phases** split the iterations, and each phase can hold some parameters. This solve keeps the focal length for five iterations:

```python
phases = (Phase(5, hold={"camera": ("f",)}), Phase(15))
staged = dense.solve(inputs, dense.Options(phases=phases), device="cpu")
print([phase.termination for phase in staged.phases])
```

The iterations of all phases must add up to `max_num_iterations`. The names for poses are `rx`, `ry`, `rz` for the rotation and `tx`, `ty`, `tz` for a move of the centre along the camera's own axes. A phase that converges ends early and the next one starts.

**GNC.** Graduated non-convexity solves first with a forgiving loss and then in stages with stricter ones, so that good matches are found before bad ones are cut off. The suggested schedule for your own data starts with a Cauchy loss of 2 pixels for 20 iterations. Two more stages use a scale of 0.5 pixels. The first ignores matches whose residual is above 10 pixels for 20 iterations, the second those above 5 pixels for 40. Every stage starts from the result of the one before. The default of `dense.Options` is the single Cauchy loss of 2 pixels of the paper. `dense.Options.gnc()` is the schedule, 80 iterations in all:

```python
robust = dense.solve(inputs, dense.Options.gnc(), device="cpu")
print([phase.termination for phase in robust.phases])
```

`dense.Options.gnc()` takes the other options as arguments. `dense.GNC(scale, caps, pilot, iterations)` returns the loss and the phases of another schedule. `iterations` is one count for every phase, or one per phase with the pilot's first, see [reuse](reuse.md#loss-values-that-change-without-a-new-compile).

## The result

`dense.solve` and `Scene.solve` return a `Solution`. Its tensors are on the device of the solve, in float64, and belong to you.

| Key | Shape | Content |
|---|---|---|
| `solution["pose"]` | (V, 12) | as `world_from_cam` |
| `solution["camera"]` | (C, P) | as `cameras.params` |
| `solution.inverse_depth`, `solution["depth"]` | (L,) | **inverse** depth of each landmark |
| `solution["log_scale"]` | (V,) | the logarithm of the depth scale of each view |

```python
depth_maps = (1.0 / solution.inverse_depth).reshape(inputs.n_views, 9, 12)  # the grid
summary = solution.summary
print(summary.initial_cost, summary.final_cost, summary.termination)
print(summary.full_report())  # one line per iteration
```

`summary.termination` names the test that ended the solve:

| `termination` | Meaning |
|---|---|
| `parameter_tolerance`, `function_tolerance`, `gradient_tolerance`, `min_radius` | converged |
| `max_iterations` | the iterations ran out. This is normal with the dense default. Look at the last lines of the report to see whether the cost still falls |
| `max_consecutive_invalid_steps` | failed. Often there are NaN values in the input |

**How well is a depth known?** Ask for statistics, either in the call or when you compile:

```python
measured = dense.solve(inputs, device="cpu", statistics=True)
per_depth = measured.statistics["depth"]
print(per_depth["count"][:5])  # valid matches with a positive weight
print(per_depth["log_depth_information"][:5])  # curvature of the cost in log depth
weights = dense.view_weight(dense.problem(inputs))
certainty = per_depth["weight_sum"].cpu().numpy() / weights
```

The sums carry each match's weight. With `per_view_norm`, the default, that is its certainty divided by the number of edges of its host. Divide by `dense.view_weight(problem)` to get the sums over certainty alone, as `certainty` above.

A large curvature means a well-fixed depth. It treats poses and cameras as known, so it is not a full uncertainty.

## When a solve looks wrong

Start with `solution.summary.full_report()`.

- **The first cost is huge.** The conventions do not match. Run with `max_num_iterations=0` from poses and depths you trust, so that the first cost is all you get. If it is still huge, check in this order: the order of the matches, the pose direction (camera to world), depth against inverse depth, (width, height) against (height, width), and the scale of the pixel coordinates.
- **The costs are NaN.** A match, a certainty or a loaded value is NaN. A NaN match is an error also where its certainty is 0.
- **Depths are about the inverse of what you expect.** `solution["depth"]` is inverse depth, as `solution.inverse_depth` says.
- **Many rejected steps with the same small rise in cost.** Matches close to the image border cross it from step to step and pay the fixed cost of an invalid match. Give matches within a pixel or two of the border a certainty of 0, and all matches outside the target image.
- **The focal length or the distortion runs away.** The motion may not show them, for example with little parallax or with a camera that only moves forward. Keep them fixed, or share one camera between the views.
- **The scale is off.** Matches do not fix it. See the gauge above.
- **CPU and GPU differ.** Small differences are expected, see [limits](limits.md#precision). For a small scene the CPU result is the reference.
