# How it works

A scene goes from its images to poses, intrinsics and depths in six steps.
`dmap.pipeline.scene.run_scene` runs them for benchmarks, and `dmap.pipeline.reconstruct` for your own images.

```text
images ──> feed-forward model ──> view graph ──> matcher ──> bundle adjustment ──> fused point cloud
            first poses, K,        image pairs    dense        poses, K,
            depths, features       to match       matches      depths
```

## 1. Images

`dmap.pipeline.image_source` finds the images, reads their sizes and EXIF orientation from the headers and decodes them in background threads.
Every image is resized for the feed-forward model, which needs a multiple of its patch size. All later steps keep the pixels of the original images.
A video benchmark feeds the model in overlapping chunks of frames.

## 2. Feed-forward model

One forward pass of a frozen feed-forward 3D model over all images gives two things:

- A **first reconstruction**: for every image a pose, a pinhole camera, a depth map and a confidence of that depth.
- The **features** of one internal layer, which the matcher reads.

The backends in `dmap.matcher.backends` support LoopMap, Pi4 and VGGT-Omega. The paper's benchmarks use VGGT-Omega.
Pi4 predicts a ray for every pixel, not a camera. Its backend fits a pinhole camera to the rays.
A configuration with predicted intrinsics shares one focal length between all images of a camera, the median of the predictions.
The protocols a model implements are in `dmap.pipeline.frontend`.

## 3. View graph

Matching all pairs is unnecessary. The view graph is the list of ordered image pairs (source, target) that are matched. `dmap.pipeline.edges` holds the rules:

- **ETH3D** uses `LeverageRule` to sample up to eight targets per source, favouring pairs that connect different parts of the graph. Each scene starts with its own random generator seeded by `pairs.seed`.
- **Your own photos and videos** use `dmap-facto`. It estimates overlap by projecting points between views and checking depth agreement. It samples up to 12 targets per image and matches each pair in both directions. It drops pairs with fewer than 16 reliable cells while keeping at least one pair per image.
- **Video benchmarks** (`AnchorRule`): evenly spaced anchor frames are matched with each other. Every other frame is matched with its nearest anchors and its neighbours in time.
- **Small sets** (`ExhaustiveRule`): every ordered pair, as for Texture-Poor.
- **A saved graph** (`SavedGraphRule`): the pairs from a file, one `.npz` a scene. `--graph-dir` names the folder of graphs.

## 4. Matcher

`dmap.matcher` turns each pair into a dense match: for every pixel of the source image, a position in the target image with sub-pixel precision and a confidence between 0 and 1.

- A small transformer adapts the model's features for matching (`dmap.matcher.adaptor`). It repeats one block a few times with the same weights, within each image and across images.
- Heads on each image give descriptors on a coarse and a finer grid (`heads`). For each source pixel, the most similar target cell is found, and a soft argmax in a window around it gives a sub-cell position (`decode`, `local_corr`).
- A convolutional refiner with RoMa's architecture corrects these coarse matches over a cascade of resolutions (`refiner`).
- By default, `dmap-facto` keeps matches whose round trip returns within 3 pixels of the start on the matching canvas. Use `--set matching.cycle_filter_px=null` to disable this check.

All work that depends on one image only is done once for that image and reused for its pairs. The high-resolution refinement of `eth3d_hr` holds the features of at most 32 images at a time and computes them again for an image it dropped.

## 5. Bundle adjustment

`dmap.ba` turns the matches into a dense bundle adjustment and solves it with [dsolve](../dsolve/README.md).
Every pixel of a source image has one unknown depth. Its matches in the target images give reprojection residuals, weighted by their confidence.
A prior keeps each log depth close to the feed-forward depth up to a scale per image, weighted by the model's confidence.
The unknowns are the poses, the depths, those scales and the free intrinsics.

The [benchmark configurations](../benchmarks/configs) specify these settings.

- The camera model and which intrinsics are free: none for Texture-Poor and calibrated TUM, one focal length for ETH3D, focal length and principal point for ETH3D-SLAM, and also k1 for TUM.
- The loss: Cauchy with a scale of 2 px for the paper's configurations. `--set ba.loss=gnc` continues the solve with the GNC stages of `dmap.ba.gnc_preset`, and your own images use them by default.
- For the two TUM configurations, a search of the rolling-shutter readout time: the solve is repeated from the same start for a global shutter, 25 ms and then in steps of 10 ms while the cost falls, up to 65 ms, and the readout time with the lowest final cost is kept.
- When the principal point or a distortion is free, two phases: 5 iterations with the principal point held, then 15 with every free parameter.

`benchmarks/score.py` scores the poses against the ground truth of a benchmark.

## 6. Fused point cloud

`dmap reconstruct` fuses the solved depths of all images on the match grid into one coloured point cloud and writes `points.ply`. Every depth gets the same vote, and depths that agree within a fixed gate become one point. The benchmarks stop after the bundle adjustment.
