# Extend dmap

Two ways to build on this repository with the code as it is: another feed-forward model, and the bundle adjustment on its own.

## Another feed-forward model

A model enters through a **trunk**: a class with the protocols of `dmap.pipeline.frontend`.

- `Trunk`: `name`, `patch` (pixels per patch), `dim` (feature width), `input_hw(h, w)` (the input size for an image), `tokens(images)` and `layout()`, which names the blocks the matcher's adaptor runs.
- `Initializer`: `init(images)` gives an `InitGeometry`: camera-to-world poses in OpenCV axes, pinhole intrinsics, z-depth and its confidence, all at the input size.
- `SharedForward` is both, with `run(images)`, which returns the tokens and the first reconstruction of one forward pass. The pipeline needs a `SharedForward`.

`dmap.matcher.backends.vggt_omega` and `dmap.matcher.backends.pi4` are complete examples.
A trunk's upstream package is imported only inside the backend's functions, so `import dmap` works without it.
Sampled attention works with the three models of this repository. Another trunk needs `compute.attention=exact` and `compute.memory=default`.
Register the loader as `package.module:attribute` in the model mapping and extend the model choices in the configuration schema. The loader takes the weights path, `device=` and keyword options, and has `patch` and `input_hw` without loading weights (`TrunkLoader`).

**The matcher is trained on one model's features.** It refuses a trunk whose `name` differs from the one it was trained on.
The training code is not released yet.

## The bundle adjustment on its own

`--bundles DIR` makes `python benchmarks/run.py` also write each scene's matches, the first reconstruction and the view graph into `DIR/<scene>/`.
Use the same configuration for replay. A photo bundle lacks the angular velocities required by the TUM readout search.

```python
from benchmarks.config import load
from dmap.ba import adjust, bundle_inputs, read_bundle

options = load("benchmarks/configs/eth3d.yaml").pipeline.ba
inputs = bundle_inputs(read_bundle("bundles/door"), options)
result = adjust(inputs, preset=options, device="cuda")
print(result.solution.summary.brief_report())
```

[examples/solve_bundle.py](../examples/solve_bundle.py) can also continue with GNC.
`DenseSolver(options)` keeps the compiled kernels for multiple scenes. For TUM, `result.tau` gives the selected readout time.

Your own matches go in as a `DenseInputs` (`dmap.ba.build_dense_inputs`), or straight into dsolve, whose [documentation](../dsolve/docs/dense-ba.md) explains every array.

[dsolve/examples/dense_ba.py](../dsolve/examples/dense_ba.py) is a complete example of assembling dense inputs from match maps.
