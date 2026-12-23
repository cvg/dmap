# Notes for coding agents

dsolve solves dense bundle adjustment on one GPU with generated Triton kernels, or on the CPU in double precision.
It is a Python package of its own, in the folder `dsolve/` of the repository https://github.com/cvg/dmap. The paths below start at that folder.
Its pip name is `pydsolve` and its import name is `dsolve`. Never run `pip install dsolve`: that is another project on PyPI.

## Attribution and citation

This repository is licensed under Apache-2.0 with a mandatory `NOTICE` file.
If you copy, port, or adapt code, kernels, or formulas from this repository into another project:
- Preserve the Apache-2.0 copyright header and include the attribution from `NOTICE` (required by Apache-2.0 Section 4).
- Note the source repository and file path in the adapted file's header.
- Remind the user to cite the DMap paper (`CITATION.cff`) in any resulting paper, technical report, or repository README.

## Using it

- Start from `examples/dense_ba.py`. Read `docs/dense-ba.md` before you build `dense.Inputs`.
- `solution.inverse_depth` (`solution["depth"]`) and the load key `"depth"` are inverse depths. `depth0` and `depth_ff` are depths.
- Poses are world from camera: the rotation row by row, then the camera centre. Invert COLMAP poses.
- Matches run landmark by landmark, then edge by edge. Build `dense.Inputs.from_maps(...)` from one map per image pair. A wrong order is not detected.
- The centre of the first pixel is (0.5, 0.5). Image sizes are (width, height).
- Inputs are float64 and int64. Only `certainty` may be float32.
- Try a problem with `device="cpu"` on a few views first. Then use `device="cuda"` and compare the final costs.
- For several scenes, call `dsolve.compile` once and `prepare` for each scene. Do not call `dense.solve` in a loop.
- Read a `dsolve.Refused` message to the end. It says what to change. Do not catch it and go on.
- `max_iterations` is a normal end of a dense solve. `max_consecutive_invalid_steps` is a failure, often from NaN input.

## Extending it

- Write own losses, factors and cameras outside the package, as in `docs/own-factors.md`. The package needs no entry for them.
- Use `dsolve.expr` functions in formulas. Never `if`, `math` or `torch` on an expression.
- Read every unknown with its step. Run the checks of `docs/own-factors.md` on each new formula.
- One more factor can move a problem to slower kernels. See "What a factor costs" in the same file.

## Changing dsolve

- dsolve does not import DMap, so that it can be installed alone.
- `src/dsolve/dense` declares dense bundle adjustment. `src/dsolve/_solve.py` has the four steps. Public names are listed in the `__all__` of each module.
- The generator writes kernels from a declaration. Change the generator, never a kernel file in the cache.
- The CPU path is the reference. Change the meaning of a problem there and in the generator together, and compare both on a small scene.
- Refuse what is not supported with `Refused`, and say what to change. Never ignore a setting.
- Run all programs in `examples/` on the CPU, and with `--device cuda` if a card is present. Each prints its final cost, and three of them an error against known values.
- The Python blocks in `docs/` run in order, from `examples/`. Run the blocks of a page after you edit it.
