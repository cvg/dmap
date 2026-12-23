<div align="center">

# dsolve

**High-performance GPU nonlinear least squares with flexible kernel generation**

[![DMap](https://img.shields.io/badge/Pipeline-DMap-2563eb)](https://github.com/cvg/dmap)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab)](#install)
[![License](https://img.shields.io/badge/License-Apache--2.0-64748b)](LICENSE)

</div>

---

dsolve solves large nonlinear least squares problems in which many small unknowns can be eliminated first, with GPU kernels generated from your Python description of the problem.
This release supports dense bundle adjustment: it refines camera poses, intrinsics and one depth for every matched pixel, from the matches between the images.

## The idea

You declare the problem once. The four steps after it each keep what the next ones can reuse.

```text
declare    what is unknown, what is measured, which loss           Python objects, no GPU work
   |
compile    GPU kernels for this form of problem                    reuse for every scene of the same form
   |
prepare    index tables and buffers for one scene                  reuse while views, pixels and edges stay
   |
load       new matches, weights or starting values                 optional, as often as you like
   |
solve      the solution, starting from the loaded values           repeat
```

`dense.solve(inputs)` runs all of them once. The same program runs on the CPU in double precision, without generated kernels. Use that for small problems and as a reference.

## Install

```bash
git clone https://github.com/cvg/dmap
cd dmap/dsolve
pip install .
```

This installs the solver alone. It is a Python package of its own in the repository of [DMap](https://github.com/cvg/dmap). Without a checkout, use `pip install "pydsolve @ git+https://github.com/cvg/dmap#subdirectory=dsolve"`. pip knows the package as `pydsolve`, because `dsolve` on PyPI is another project. In Python it is `import dsolve`.

You need Linux, an NVIDIA GPU, Python >= 3.12, NumPy, a CUDA build of torch >= 2.13 and Triton >= 3.7. The first solve on the GPU builds kernels for the problem, and later runs reuse them from disk.

For long sequences (about 500 images and more) also install NVIDIA's sparse solver cuDSS with `pip install ".[cudss]"`. It is a separate NVIDIA product under its own licence.

<details>
<summary><b>C compiler and tested versions</b></summary>

Triton compiles a small C module on first use, so a GPU run also needs a C compiler and the Python headers. On Ubuntu, `sudo apt install gcc python3-dev` installs both for the system's Python. The Pythons that conda and uv install bring the headers with them.

| torch | Triton | What we ran |
| --- | --- | --- |
| 2.14.1 (CUDA 13.0 build) | 3.8.0 | dsolve and its test suite |
| 2.15.0 (CUDA 13.2 build) | 3.9.0 | dsolve and its test suite |
| 2.16.0 | 3.9.0 | the examples from a clean install, not the test suite |
| 2.13.0 | 3.7.1 | the dense bundle adjustment (Python 3.12), not the whole test suite |

The last stack is the newest PyTorch on Hugging Face ZeroGPU. There dsolve uses its fallbacks for an untested Triton, with a slower first launch and slower kernel builds.

</details>

## A complete example

Two cameras, 0.2 units apart, look at a wavy surface. The depths start 10 % wrong and the matches correct them.

```python
import numpy as np
from dsolve import Camera, CameraRows, dense

f, width, height = 500.0, 640.0, 480.0
x, y = np.meshgrid(np.arange(20.0, width, 40.0), np.arange(20.0, height, 40.0))
pixel = np.stack([x.ravel(), y.ravel()], axis=1)  # 192 pixels, the same in both views
depth = 3.0 + np.sin(pixel[:, 0] / 100.0)
shift = np.stack([f * 0.2 / depth, np.zeros(len(depth))], axis=1)
match = np.concatenate([pixel - shift, pixel + shift])  # in view 1, then in view 0
inside = (match[:, 0] > 0) & (match[:, 0] < width)

no_rotation = np.eye(3).ravel()
inputs = dense.Inputs(
    # One row per view: the world-from-camera rotation (9 numbers), then the camera centre.
    world_from_cam=np.array([[*no_rotation, 0, 0, 0], [*no_rotation, 0.2, 0, 0]]),
    camera_model="PINHOLE",
    cameras=CameraRows(
        params=np.array([[f, f, width / 2, height / 2]]),
        image_size=np.array([[width, height]]),
    ),
    camera_of_view=np.array([0, 0]),  # both views use camera 0
    # One row per pixel with an unknown depth: 192 pixels of view 0, then 192 of view 1.
    host_of_pixel=np.repeat([0, 1], len(pixel)),
    pixel_xy=np.tile(pixel, (2, 1)),
    depth0=np.tile(1.1 * depth, 2),  # the start
    depth_ff=np.tile(
        1.1 * depth, 2
    ),  # a predicted depth to stay close to, up to a scale
    depth_conf=np.full(2 * len(pixel), 0.01),  # how much to trust it
    # One match per pixel and edge. View 0 is matched into view 1 and back.
    edges=np.array([[0, 1], [1, 0]]),
    match_uv=match,
    certainty=inside.astype(float),  # the weight of a match, 0 switches it off
)
options = dense.Options(camera=Camera("PINHOLE", free=()))  # keep the intrinsics fixed
solution = dense.solve(inputs, options, device="cpu")  # or device="cuda"

solved = 1.0 / solution.inverse_depth.cpu().numpy()  # the solver works in 1 / depth
print(solution.summary.brief_report())
print("largest depth error:", np.abs(solved - np.tile(depth, 2)).max())
```

[docs/dense-ba.md](docs/dense-ba.md) explains every array. [examples/dense_ba.py](examples/dense_ba.py) does the same with more views and several matches per pixel, from one match map per image pair.

## What this release does

| Supported | Not in this release |
| --- | --- |
| dense bundle adjustment: one inverse depth per pixel, matched into any number of other views | tracks: a 3D point seen in many views |
| poses, intrinsics (shared by views or one set per view), a depth scale per view | camera rigs: several cameras that move as one |
| nine camera models, and [your own](docs/own-factors.md) | positioning: camera centres from directions, without depths |
| robust losses, depth priors, and your own losses and factors | |
| NVIDIA RTX 4090, RTX 5090 and GH200, and the CPU for small problems | |

The H100 is supported too, but we have [not yet checked it with this package](docs/limits.md#cards).
Tracks and rigs are refused by name before any kernel is built. Some combinations of factors use a slower general path: [which factor runs where](docs/own-factors.md#what-a-factor-costs).

## Documentation

| Guide | What it covers |
| --- | --- |
| [Dense bundle adjustment](docs/dense-ba.md) | arrays, conventions, options, reading the result |
| [Reuse](docs/reuse.md) | many scenes, new values, phases, long sequences |
| [Own losses, factors and cameras](docs/own-factors.md) | writing your own expressions, and what they cost |
| [How it works](docs/how-it-works.md) | from the declaration to the kernels |
| [Limits](docs/limits.md) | what is refused, cards, memory, precision |
| [Roadmap](ROADMAP.md) | what is planned |
| [Notes for coding agents](AGENTS.md) | conventions and attribution |

## Acknowledgements

The Levenberg-Marquardt and trust region rules and the option defaults follow [Ceres Solver](https://github.com/ceres-solver/ceres-solver) (BSD-3-Clause), and the camera conventions follow [COLMAP](https://github.com/colmap/colmap) (BSD-3-Clause).

## Citation

dsolve was written for the paper [DMap](https://github.com/cvg/dmap). If you use it, please cite the paper:

```bibtex
@inproceedings{jiang2027dmap,
  title     = {{DMap}: Efficient Dense Matching and Bundle Adjustment for Accurate {3D} Reconstruction},
  author    = {Jiang, Xudong and Lindenberger, Philipp and Sarlin, Paul-Edouard and Galliani, Silvano and Vogel, Christoph and Hong, Sunghwan and Pollefeys, Marc},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

If you adapt code or kernels, keep the copyright headers and include [NOTICE](NOTICE).
See [CITATION.cff](CITATION.cff) for the paper and software citations.

## Licence

Apache-2.0. cuDSS is not part of dsolve and has its own licence.
