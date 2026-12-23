# Reuse

The first compile builds the kernels for a new form of problem. Preparing a scene takes much less, and loading new values less still. This page shows how to do each step only when it is needed.

The code blocks of this page run in order, as one script, from the folder `examples/`. [examples/many_scenes.py](../examples/many_scenes.py) is a longer version with timings.

## The four steps

```python
from dataclasses import replace

import dsolve
import numpy as np
from dense_ba import make_scene
from dsolve import CameraRows, Phase, dense

device = "cpu"  # or "cuda"
inputs, _, _ = make_scene()

problem = dense.problem(inputs)
compiled = dsolve.compile(problem, device=device)
with compiled.prepare(problem) as scene:
    solution = scene.solve()
```

- `dsolve.compile` reads the form of the problem and builds the kernels. It returns a **compiled class**, which serves every problem of that form.
- `compiled.prepare` builds the index tables and buffers of one **scene**, and loads its first values.
- `scene.solve` starts from the loaded values every time. It does not continue from the last solution.
- Leaving the `with` block releases the buffers. `scene.close()` does the same. Solutions stay valid.

`dense.solve(inputs, options)` and `dsolve.solve(problem)` do all of this once.

## Many scenes

Keep the compiled class and prepare each scene against it. The number of views, pixels, edges and cameras may differ.

```python
for views, seed in ((4, 1), (8, 2)):
    other = make_scene(views, seed=seed)[0]
    with compiled.prepare(dense.problem(other)) as scene:
        print(views, scene.solve().summary.final_cost)
```

The other scenes must be declared with the same options. If the form differs, `prepare` refuses the problem and names the setting that differs:

```python
damped = dense.trust_region(max_trust_region_radius=1e16, landmark_damping=0.1)
try:
    compiled.prepare(dense.problem(inputs, dense.Options(solver=damped)))
except dsolve.Refused as refused:
    print(refused)  # solver landmark_damping -- compiled with 0.0, this problem has 0.1
```

`scene.explain()` says which class serves a scene and how its camera system is solved.

On CUDA, a dense preset includes both 32-bit and 64-bit indexing. `prepare` chooses the width for each scene. It uses 64 bits if any array has at least 2^31 entries or a derived table needs wider indices. The positions of N matches count as 2N entries. You can compile on a small scene and reuse that class for a large one.

The disk cache keeps both widths. A later process with the same declaration, software stack and GPU architecture can load the kernels without rebuilding them.

## New values on the same scene

`scene.load` replaces values. Everything you leave out keeps its loaded value.

```python
scene = compiled.prepare(problem)
scene.load({"data": {("reproj", "uv"): inputs.match_uv + 0.1}})
moved = scene.solve()

# Continue from a solution: make it the new start.
scene.load({"initial": moved.values})
again = scene.solve()
print(moved.summary.final_cost, again.summary.final_cost)
```

| What | Key in `load` | Unit |
|---|---|---|
| start poses | `"initial"`, `"pose"` | rotation, then centre in scene units |
| start intrinsics | `"initial"`, `"camera"` | parameters in the order of the model |
| start depth scales | `"initial"`, `"log_scale"` | natural logarithm |
| start depths | `"initial"`, `"depth"` | **inverse** depth, 1 / scene unit |
| host pixels | `"data"`, `("depth", "pixel")` | pixels |
| matches | `"data"`, `("reproj", "uv")` | pixels |
| certainty | `"weights"`, `("reproj", 0)` | none |
| predicted depth | `"data"`, `("depth_prior", "target")` | depth in scene units |
| prior weight | `"weights"`, `("depth_prior", 0)` | `Prior.weight * depth_conf` |

The names are those of the unknowns and factors that `dense.problem` declares: `"reproj"` is the factor of the matches and `"depth_prior"` the one of the prior. The number 0 selects the array in the factor's weight. With a factor of your own, use the name you gave it.

A depth loaded under `"depth"` by mistake is a valid number and starts the solve at a wrong place. Load `1.0 / depth`.

With `device="cuda"` you can load tensors that are already on the card. `load` copies them, so you may overwrite them afterwards. With `donate=True` the scene takes them over without a copy, and you must not touch them again. `prepare` has the same option for the arrays of the problem.

## What makes which step necessary

| You change | Step |
|---|---|
| tolerances, trust region radii, fewer iterations | none, pass `scene.solve(solver=...)` |
| matches, certainties, host pixels, predicted depths, prior weights, starting values | `load` |
| the number of views, pixels or edges, which views are matched, which views share a camera, image sizes | `prepare` |
| the split of the iterations among the same phases | `prepare` |
| the camera model or its free parameters, the gauge, what is held | `compile` |
| a factor added or removed, the kind of loss, a number written into the loss | `compile` |
| more iterations than before, `landmark_damping`, `jacobi_scaling`, the limits of the diagonal | `compile` |
| what the phases hold, the number type of the certainty, `statistics`, the device | `compile` |

```python
quick = replace(problem.solver, max_num_iterations=3)
print(scene.solve(solver=quick).summary.brief_report())

try:
    scene.solve(solver=replace(problem.solver, max_num_iterations=100))
except dsolve.Refused as refused:
    print(refused)  # says what was asked, why not, and what to change
scene.close()
```

If you want to try several iteration limits, compile with the largest one. With phases the number of iterations is fixed.

## Phases

Phases are stages of one solve on one prepared scene. Each stage can hold parameters. With `restart=True` a stage starts a fresh trust region from the result so far. Without it the trust region and the counts carry on.

```python
phases = (Phase(5, hold={"camera": ("f",)}), Phase(15, restart=True))
problem = dense.problem(inputs, dense.Options(phases=phases))
staged = dsolve.solve(problem, device=device)
for phase in staged.phases:
    print(phase.termination, phase.final_cost)
```

## Loss values that change without a new compile

A number written into a loss, as in `CauchyLoss(a=Pixels(2.0))`, becomes part of the kernels. Every new value then needs its own compile. A **run-time value** is a named number in the loss that each solve, or each phase, may set.

`dsolve.Runtime(name, start)` names such a value. The scale and the cap of a loss take one. `factors.CappedCauchyLoss` is a Cauchy loss that charges a fixed cost above its cap, and an infinite cap removes it:

```python
from dsolve import Runtime, factors

loss = factors.CappedCauchyLoss(
    factors.Pixels(Runtime("scale", 2.0)),
    factors.Pixels(Runtime("cap", float("inf"))),
    invalid="ceiling",
)
problem = dense.problem(inputs, dense.Options(loss=loss))
with dsolve.compile(problem, device=device).prepare(problem) as scene:
    for values in ({"scale": 2.0}, {"scale": 0.5, "cap": 5.0}):
        print(values, scene.solve(values=values).summary.final_cost)
```

A phase sets values for itself and the phases after it, `Phase(20, values={"scale": 0.5, "cap": 40.0}, restart=True)`. `dense.GNC()` returns such a loss and its phases, and `dense.Options.gnc()` uses them.

## Long sequences

Two things grow with the length of a sequence: the system of camera unknowns and the matches.

### The camera system

After the depths are eliminated, about 7 unknowns remain per view: 6 for the pose and 1 for the depth scale. Intrinsics come on top. A dense matrix over all of them needs 8 * (7 V)^2 bytes for V views. That is 98 MB for 500 views and 4.4 GB for 3,360. In a video each view is matched only to its neighbours, so most of that matrix is zero.

On CUDA dsolve can store only the nonzero blocks and factor them with NVIDIA's cuDSS. It chooses the sparse form while preparing a scene when

- the camera system has at least 3,500 unknowns, which is 500 views with 7 each,
- few enough entries of its dense form are nonzero: at most 8 %, from 6,000 unknowns on at most 12 %, and on RTX 50 cards, where the sparse form works in windows to save memory, at most 21 %, and
- the problem has a sparse plan on this machine, which includes that cuDSS is installed (`pip install "./dsolve[cudss]"`).

A dense form that does not fit the device's memory is never chosen while a sparse plan exists. Otherwise it uses the dense form. Below about 500 views the dense form is as fast or nearly so, and needs no extra package.

This automatic choice is the default of `dsolve.compile`. `camera_system="dense"` or `"sparse"` forces one form, and `scene.explain()` says which form a scene took and why:

```python
compiled = dsolve.compile(problem, device=device, camera_system="dense")
with compiled.prepare(problem) as scene:
    print(scene.explain())  # camera system: dense, ... unknowns
```

The sparse form runs on CUDA only. A class compiled with `"auto"` builds the kernels of both forms.

If cuDSS runs out of memory during a solve, the solve fails with a message. It does not change to the dense form on its own.

### Loading the matches view by view

If all matches do not fit in memory at once, a scene can be prepared without them and filled one host view after the other. The solver keeps what it needs of each view and drops the rest.

Declare the problem with `match_uv=None` and `certainty=None`. Then `scene.load(sources=...)` takes the rows of one host view after the other, as in `match_uv`. Each view's rows must be on the scene's device in the types the problem declares, float64 positions and float32 certainty. On CUDA they must also be ready on the current stream, which a copy made with torch on that stream is:

```python
import torch

counts = inputs.edges_per_view() * inputs.pixels_per_view()  # the rows of each view
ends = np.cumsum(counts)


def read_matches(host):  # your function: here a slice of the complete arrays
    rows = slice(ends[host] - counts[host], ends[host])
    return inputs.match_uv[rows], inputs.certainty[rows].astype(np.float32)


def views():
    for host in range(inputs.n_views):
        uv, certainty = read_matches(host)
        uv = torch.as_tensor(uv, dtype=torch.float64, device=device)
        certainty = torch.as_tensor(certainty, dtype=torch.float32, device=device)
        yield (
            host,
            {"data": {("reproj", "uv"): uv}, "weights": {("reproj", 0): certainty}},
        )


streamed = dense.problem(replace(inputs, match_uv=None, certainty=None))
with dsolve.compile(streamed, device=device).prepare(streamed) as scene:
    scene.load(sources=views())
    print(scene.solve().summary.final_cost)
```

Views come in increasing order, each one once. Afterwards the matches cannot be replaced in this scene, and neither can the starting values: prepare another scene instead.

### Planning memory

- **Your arrays.** One match takes 16 bytes for its position and 4 or 8 for its certainty. 100 million matches are 2.0 to 2.4 GB before the solver allocates anything.
- **The scene.** Prepare one, then read `torch.cuda.memory_allocated()` before and after. Peak use during a solve is higher: read `torch.cuda.max_memory_allocated()`.
- **Copies.** `donate=True` avoids a second copy of arrays that are already on the card.
- **The camera system.** Use the formula above for the dense form. Factoring needs at least one more copy.

`scene.required_bytes` is what a scene holds on its device, its buffers and the solver's state. Prepare with `allocate=False` to read it before anything is allocated:

```python
with dsolve.compile(problem, device=device).prepare(problem, allocate=False) as scene:
    print(scene.required_bytes, "bytes")
    scene.allocate()
    scene.solve()
```

It leaves out your own arrays and the workspaces of a solve.
