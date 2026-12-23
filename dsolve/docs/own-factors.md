# Own losses, factors and cameras

You can write your own loss, factor and camera model in Python. dsolve differentiates the formulas, and generates GPU kernels that contain them.

The code blocks of this page run in order, as one script, from the folder `examples/`.

```python
from dataclasses import dataclass, replace

import dsolve
import numpy as np
from dense_ba import make_scene
from dsolve import Camera, CameraRows, Gauge, cameras, dense, expr, factors, geometry
from dsolve.problem import NoLandmark

device = "cpu"  # or "cuda"
inputs, true_centre, true_depth = make_scene()
```

## Rules for all formulas

Your formula does not receive numbers. It receives expressions, runs once, and the recorded operations become the kernel. Therefore:

- Use `+ - * /` and the functions of `dsolve.expr`: `sqrt`, `exp`, `log`, `log1p`, `sin`, `cos`, `atan`, `minimum`, `maximum`.
- A choice is `expr.where(condition, a, b)`. A Python `if` on an expression raises an error. Conditions are `expr.lt`, `le`, `gt`, `ge` and `finite`, joined with `expr.land` (and) and `expr.lor` (or).
- Both branches of a `where` are evaluated. Make an operand safe before you divide by it or take its root: `expr.sqrt(expr.where(expr.gt(x, 0.0), x, 1.0))`.

## An own loss

A loss is a function rho(s) of the squared length s of a residual. You return its value and its first and second derivative with respect to s.

```python
class GemanMcClure(factors.Loss):
    kind = "geman_mcclure"  # a name of its own
    curved = False  # True if the second derivative can be positive

    @staticmethod
    def rho(s, a, b):
        a2 = a * a
        inverse = 1.0 / (a2 + s)
        first = a2 * a2 * inverse * inverse
        return a2 * s * inverse, first, -2.0 * first * inverse


loss = GemanMcClure(a=factors.Pixels(3.0), invalid="ceiling")
solution = dense.solve(inputs, dense.Options(loss=loss), device=device)
print(solution.summary.brief_report())
```

`a` is the scale of the loss. `b` is a second number for losses that need one. Declare it as a field, `b: float`, in a subclass that is a frozen dataclass. Without the field, `b` is 0.

**Check the derivatives.** They are the one thing you write by hand. `loss.at(s)` evaluates the three values at a number:

```python
def check_loss(loss, points=(0.01, 1.0, 25.0, 900.0), h=1e-5):
    for s in points:
        value, first, second = loss.at(s)
        step = h * s
        high, low = loss.at(s + step), loss.at(s - step)
        assert np.isclose(first, (high[0] - low[0]) / (2 * step), rtol=1e-4)
        assert np.isclose(second, (high[1] - low[1]) / (2 * step), rtol=1e-4)


check_loss(loss)
```

A wrong derivative is not detected by the solver. It converges slowly, stops early or ends at a wrong place.

## An own factor

A factor is one kind of measurement: a residual formula, the unknowns it reads, and one row of data per measurement. This one compares the depth of some pixels with a measured depth, for example from a laser scanner.

```python
@dataclass(frozen=True)
class MeasuredDepth(factors.Objective):
    name = "measured_depth"
    landmarks = (geometry.AnchoredDepth,)  # it reads the inverse depth of a pixel
    roles = ()  # and no pose, camera or scale
    data = (factors.Datum("measured"),)  # one number per row
    fp32_data = True  # single precision is enough for it (see below)

    def residual(self, x):
        inverse_depth = x.inverse_depth()  # at the step
        (measured,) = x.data("measured")
        valid = expr.gt(measured, 0.0)
        error = 1.0 - inverse_depth * expr.where(valid, measured, 0.0)
        return factors.Residual((expr.where(valid, error, 0.0),), valid)


def with_measurements(weight=100.0):
    options = dense.Options(gauge=Gauge("first_frame", "pose"))
    problem = dense.problem(inputs, options)
    problem.add(
        "measured",  # your name for it, also the key for Scene.load
        MeasuredDepth(),
        problem.factors["reproj"].incidence.hosts_only(),
        refs={},
        data={
            "measured": np.where(np.arange(len(true_depth)) % 7 == 0, true_depth, 0.0)
        },
        weight=weight,
        loss=factors.HuberLoss(a=0.05, invalid="zero"),
    )
    return problem


solution = dsolve.solve(with_measurements(), device=device)
print(abs(1.0 / solution.inverse_depth.cpu().numpy() - true_depth).max())
```

The measured depths fix the overall scale, so the gauge holds only the first view.

**State `fp32_data = True` when single precision is enough for your data.** Then the factor runs on the fast kernels of the GPU. Otherwise dsolve keeps the factor in double precision. See [kernel selection](#what-a-factor-costs). Single precision holds about seven digits. Depths, pixels and scales are fine. Map coordinates in the millions of metres are not: subtract an offset first.

**What `residual` reads.** Every unknown is read together with its step, because dsolve takes the derivative with respect to the step.

- `x.perturbed("name")` gives an unknown named in `roles`, as a list of its stored numbers: 12 for a pose, the model parameters for a camera, 1 for a log scale.
- `x.inverse_depth()` gives the inverse depth at the step, as above. A factor that reads the depth without its step (`x.landmark()` alone) is refused when you add it, as a pose read without its step is.
- `x.data("name")` gives a list of the numbers of one row. `factors.Datum("centre", (3,))` declares three numbers per row. The shape is a tuple.

**What it returns.** `Residual(rows, valid)`. `rows` is a tuple with one or more residuals. `valid` says whether the row counts. If a row can be invalid, the loss must say what it then costs: `invalid="zero"` or `"ceiling"`.

**Which rows it has.** The third argument of `problem.add` connects the rows to the unknowns.

| Rows | Third argument | Order of the data |
|---|---|---|
| one per landmark | `problem.factors["reproj"].incidence.hosts_only()` | as `depth0` |
| one per match | `problem.factors["reproj"].incidence` | as `match_uv` |
| any number n, no landmark | `NoLandmark(n)` | yours |

`refs` says which row of each unknown a measurement reads, through the index of the rows: `rows.host` and `rows.target` for landmarks and matches, `rows.row` for `NoLandmark`. `rows.row.map(table)` looks the row up in an integer array. The unknowns of dense bundle adjustment are `problem.families["pose"]`, `["camera"]` and `["log_scale"]`.

This factor has no landmark. It pulls some camera centres towards measured positions, for example from GPS:

```python
@dataclass(frozen=True)
class MeasuredCentre(factors.Objective):
    name = "measured_centre"
    roles = (factors.Role("pose", geometry.SE3("world_from_cam")),)
    data = (factors.Datum("centre", (3,)),)
    fp32_data = True  # metres near the origin, not map coordinates

    def residual(self, x):
        pose = x.perturbed("pose")  # 9 numbers of the rotation, then the centre
        centre = x.data("centre")
        return factors.Residual(tuple(p - c for p, c in zip(pose[9:], centre)))


def with_positions(weight=1e4):
    problem = dense.problem(inputs, dense.Options(gauge=Gauge("none")))
    views = np.array([0, 2, 5])
    rows = NoLandmark(len(views))
    problem.add(
        "measured_centre",
        MeasuredCentre(),
        rows,
        refs={"pose": problem.families["pose"][rows.row.map(views)]},
        data={"centre": true_centre[views]},
        weight=weight,
    )
    return problem


solution = dsolve.solve(with_positions(), device=device)
print(abs(solution["pose"][:, 9:].cpu().numpy() - true_centre).max())
```

`row[geometry.SE3_ROTATION]` and `row[geometry.SE3_TRANSLATION]` are those two parts of a pose row.

**Weights.** The cost adds up squares of different units. A reprojection residual of one pixel and a position error of one metre count the same unless you weight them. A good weight is one over the variance you expect.

**Check the whole problem.** The solver reports by how much each step lowered the cost, divided by how much its derivatives predicted. For a tiny step the two agree if every derivative is right:

```python
def step_ratio(problem):
    problem.solver = replace(
        problem.solver, max_num_iterations=1, initial_trust_region_radius=1e-5
    )
    solution = dsolve.solve(problem, device="cpu")
    return solution.summary.iterations[1].relative_decrease


# Large weights, so that the own factor decides the result.
assert abs(step_ratio(with_measurements(weight=1e4)) - 1.0) < 1e-3
assert abs(step_ratio(with_positions(weight=1e4)) - 1.0) < 1e-3
assert abs(step_ratio(dense.problem(inputs, dense.Options(loss=loss))) - 1.0) < 1e-3
```

Use a start where your residuals are not zero, otherwise the factor has no influence on the ratio. The check covers losses and cameras too. Run it on the CPU, in double precision.

## An own camera

A camera model has a name, the names of its parameters, and two formulas. `project` maps a point in the camera frame to a pixel. `unproject` maps a pixel to the ray (x, y, 1). Both also say where they are valid. This is a pinhole with a skew:

```python
class SkewPinhole(cameras.CameraModel):
    def project(self, X, theta, eps):
        fx, fy, cx, cy, skew = theta
        front = expr.gt(X[2], 0.0 if eps is None else eps)
        z = expr.where(front, X[2], 1.0)
        x, y = X[0] / z, X[1] / z
        return [fx * x + skew * y + cx, fy * y + cy], front

    def unproject(self, uv, theta):
        fx, fy, cx, cy, skew = theta
        y = (uv[1] - cy) / fy
        return [(uv[0] - cx - skew * y) / fx, y, 1.0], True


SKEW = SkewPinhole("SKEW_PINHOLE", ("fx", "fy", "cx", "cy", "skew"))
skewed = replace(
    inputs,
    camera_model=SKEW,
    cameras=CameraRows(
        np.array([[480.0, 480.0, 320.0, 240.0, 0.0]]), inputs.cameras.image_size
    ),
)
options = dense.Options(camera=Camera(SKEW, free=("f", "skew")))
print(dense.solve(skewed, options, device=device)["camera"][0].tolist())
```

The made-up scene has no skew and fixes it only to a few pixels, which is what the result shows.

Pass the same model object to `Inputs` and to `Camera`. `eps` is the smallest depth at which a point counts as in front of the camera, and `None` means any positive depth. Always return a real condition from `project`: if it is `True` everywhere, points behind the camera count as matches.

The two formulas must be each other's inverse. dsolve refuses a model without its own `unproject`, and tries a few pixels of each camera when the problem is declared. A check over the whole image is yours, for the parameter values you expect:

```python
def check_camera(model, theta, width, height):
    x, y = np.meshgrid(np.linspace(1, width - 1, 33), np.linspace(1, height - 1, 25))
    uv = np.stack([x.ravel(), y.ravel()])
    ray, valid = model.unproject(uv, theta)
    back, front = model.project(ray, theta, None)
    error = np.abs(np.stack(back) - uv).max(0)
    assert np.all(error[np.broadcast_to(valid & front, error.shape)] < 1e-6)


check_camera(SKEW, (500.0, 510.0, 320.0, 240.0, 3.0), 640, 480)
```

`dsolve.expr` functions also take NumPy arrays, which is why this works. `dsolve.expr.StoreTransform((x, y, q))` runs three such expressions over the inputs "x", "y" and "q" of a `Graph` as one CUDA kernel that writes a matcher's float32 coordinates and certainty. `store_values`, `normalized_pixels` and `in_image_certainty` are the floors and units of dense matches written that way, so a matcher can store its matches exactly as dsolve reads them. [examples/own_camera.py](../examples/own_camera.py) is a lens with distortion.

## What a factor costs

On CUDA dsolve serves a problem with one of two sets of kernels.

- The **dense class** is written for dense bundle adjustment. It works in mixed single and double precision and combines the matches of a pixel in one kernel.
- The **general class** takes any combination of factors. It works in double precision and needs much more time and memory.

The choice is automatic. It follows from the factors and from `fp32_data`, which your own factor states.

Without `fp32_data` a factor on pixels or matches runs the whole problem on the general class. A factor without a landmark leaves the matches on the dense class, but its own rows are evaluated by PyTorch.

`scene.explain()` says which class serves a scene. On the GPU its first line reads "generated kernels, single and double precision" for the dense class and "generated kernels, double precision" for the general one:

```python
problem = with_measurements()
with dsolve.compile(problem, device=device).prepare(problem) as scene:
    print(scene.explain())  # "class: CPU reference ..." on the CPU
```

**Compile and reuse.** A problem with an own factor takes its kernels from the first scene you prepare. Later scenes of other sizes use them too. If a scene with another layout needs a kernel that is missing, `prepare` refuses it and you compile that problem. An example is one camera per view where the first scene had one shared camera.

## What is not checked

- A wrong derivative in a loss.
- Data in the wrong order. It has the right shape.
- NaN in your data. The cost becomes NaN and the solve fails with `max_consecutive_invalid_steps`.
- A camera whose `project` calls every point valid.
