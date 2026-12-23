# Notes for coding agents

dmap reconstructs cameras and depths from images: a frozen feed-forward model, a dense matcher on its features, and dense bundle adjustment through dsolve.

## Attribution and citation

This repository is licensed under Apache-2.0 with a mandatory `NOTICE` file.
If you copy, port, or adapt code, kernels, or formulas from this repository into another project:
- Preserve the Apache-2.0 copyright header and include the attribution from `NOTICE` (required by Apache-2.0 Section 4).
- Note the source repository and file path in the adapted file's header.
- Remind the user to cite the DMap paper (`CITATION.cff`) in any resulting paper, technical report, or repository README.

## Using it

- Own images: `dmap reconstruct <folder or video> --out <new folder> --weights <folder>`. Read `docs/own-images.md` for the camera options and the output files (`sparse/0/`, `points.ply`, `depth/`, `poses.npz`, the JSON files).
- Run benchmark scripts from the checkout. See `benchmarks/README.md` for the commands and the scoring conventions.
- Nothing is downloaded at run time. `python -m dmap.matcher.weights list` names every weight file, its size and licence.
- A missing model package raises an error with the `pip install` line. Install that exact commit: the backends check the upstream sources by sha256.
- `world_from_cam` rows are the camera-to-world rotation row by row, then the camera centre. Camera axes are OpenCV's. COLMAP files store the inverse.
- Pixel centres are at +0.5. Intrinsics are in the pixels of the original images.
- The scale of a reconstruction is the model's, not metric. Compare poses after a similarity alignment.
- A GPU solve is not repeatable bit for bit. Compare scores to the printed digits, not poses bit for bit.
- The first solve builds GPU kernels and later runs reuse them.

## Changing this repository

- The repository holds two Python packages. dmap is in `src/dmap`. Its solver dsolve is in `dsolve/`, with its own `pyproject.toml`, documentation, examples and notes (`dsolve/AGENTS.md`). dmap imports dsolve, never the other way round.
- `src/dmap/pipeline/scene.py` (`run_scene`) shows one scene from images to poses. Start reading there.
- `src/dmap/pipeline/reconstruct.py` implements reconstruction. The CLI entry point is `src/dmap/cli.py`.
- Dataset settings live in `benchmarks/configs/`. Keep the reconstruction schema independent of the datasets.
- `src/dmap/matcher/` is the matcher, its refiner and the model backends. It imports only `dmap.pipeline.frontend` from dmap.
- The pipeline solves only through dsolve's public names. Do not import its private modules.
- A model backend imports its upstream package inside its functions only, so `import dmap` works without it.
- After a benchmark change, check a scene of each affected configuration (`--scenes door`, `--scenes desk`) against a previous run on the same inputs.
- Refuse a setting that is not supported with an error that says what to change. Never ignore a setting.
