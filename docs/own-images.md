# Your own photos and videos

`dmap reconstruct` takes one folder of photos or one video and gives the cameras, the poses, a depth map of each image and a point cloud.
It needs no ground truth and no dataset layout.

```bash
dmap reconstruct photos/ --out result/ --weights weights/
dmap reconstruct walk.mp4 --out result/ --weights weights/ --fps 4 --max-images 300
```

`--out` must be a new or empty folder. The command checks it first. It checks the LoopMap installation and weights before reading photos or decoding video. See [installation](install.md) for the pinned code and the ungated Pi4 alternative.

## What goes in

**Photos.** Every readable image under the folder counts, also in subfolders. Hidden folders and folders named `mask` or `masks` are left out.
The command prints how many images each subfolder holds and names every file it skipped, by suffix.
HEIC photos need `pip install pillow-heif`. Without it the command stops and says so.
Raw DNG files are skipped, because only their small preview can be read: export them to TIFF or JPEG. 16-bit TIFF files are read.

**Sideways photos.** The EXIF orientation is applied first. When most photos are landscape and some portrait, or the other way round, the photos of the smaller part are turned by a quarter turn for the models and the matcher, and the results are turned back. The command prints which photos it turned.
The default `camera.turn=auto` turns portrait photos among landscape ones to the left and landscape photos among portrait ones to the right. In a tie, the first rectangular photo decides. Set `--set camera.turn=left`, `right` or `off` to change this. Check EXIF orientation if a sideways photo has the same aspect ratio as the others.

**Video.** When the source is one file, it is read as a video (one photo alone is refused). It is read with OpenCV and sampled at `--fps` frames a second (4 by default).
The command prints the number of frames and the disk space they need, and writes them as PNG files into `result/images/`.
Use `--sequential` for a folder of frames in filename order. Videos and sequential frames default to `--cameras single` unless you supply a camera table, pass a COLMAP model folder to `--intrinsics` or choose a sharing mode. Pass `--cameras auto` to allow zoom splits. All inputs use the same matching and adjustment settings, including two views.

Keep frames at their recorded size because downscaling makes the pixel tolerance in bundle adjustment looser in the original video.

**How many.** `--max-images N` keeps N photos or frames, evenly spaced, the first and the last included.

## Settings and replay

Choose the feed-forward model with `--model loopmap`, `--model pi4` or `--model vggt-omega`. Without the flag it is LoopMap. The default weights folder is `weights/`.

Each run saves `config.yaml` before loading the models. Use it to repeat a run or start from a smaller file that sets only the fields you need.

```bash
dmap reconstruct photos/ --out first/ --model pi4 --set matching.pairs_per_view=8
dmap reconstruct photos/ --out again/ --config first/config.yaml
dmap reconstruct photos/ --out test/ --config first/config.yaml --set ba.loss=cauchy
```

Repeat `--config FILE` to merge files from left to right. A later file replaces a list in full and changes only the supplied fields of a mapping. Short flags such as `--fps` take precedence over files. Repeated `--set KEY=VALUE` overrides apply last, in order, with YAML values. Setting a field both ways on the command line is an error. Camera paths in a file are relative to that file. Paths on the command line are relative to the working directory.

The default graph selects up to 12 targets per view and matches each selected pair in both directions. The cycle filter checks a round trip within 3 pixels on the matching canvas. Set `matching.cycle_filter_px=null` to disable it. The refiner runs through strides 4, 2 and 1 with an anchor of 512 pixels and eight pairs at a time (`matching.refine_batch`). `matching.refine_scale` defaults to 1 and `matching.ba_stride` to 4, one stored match per four canvas pixels along each axis. Their ratio times 16 must be an integer. Set `matching.hr_refine=true` for a second cascade at twice the resolution.

The default loss is graduated non-convexity (`gnc`). The pilot uses Cauchy at 2 px for 20 iterations. The next stages use 0.5 px with caps of 10 px for 20 iterations and 5 px for 40 iterations. All capped stages share one scale. For example, `--set ba.gnc_schedule.2.iterations=30` changes the last stage. The alternative `ba.loss=cauchy` runs only the Cauchy solve, with scale and iterations under `ba.cauchy`.

## GPU and host memory

The model's global attention samples its keys above 53,248 tokens (`compute.attention=sampled`), about 77 photos with LoopMap or Pi4 and 52 with VGGT-Omega. Smaller sets run the full attention. `compute.attention=exact` never samples and needs more time and GPU memory. `sampled_fast` keeps fewer keys than `sampled` and needs LoopMap.

`compute.memory=auto` starts with `lean` and switches to `offload` if the lean estimate exceeds free GPU memory. Offload keeps more intermediate tensors on the host. Both modes cache refiner features on the GPU, up to `compute.feature_cache_gib` (24 by default). With exact attention, `auto` selects `default`, and the command stops if the estimate exceeds the available memory. The saved config records the selected mode. Use `--set compute.memory=auto` to estimate again on another card.

```bash
dmap reconstruct photos/ --out exact/ --set compute.attention=exact --set compute.memory=lean
dmap reconstruct photos/ --out large/ --config examples/large_scene.yaml
dmap reconstruct photos/ --out offload/ --set compute.memory=offload
```

The [large-scene config](../examples/large_scene.yaml) uses `sampled_fast`, refines the matches at 3/4 of the resolution (`matching.refine_scale=0.75`) and halves the cycle filter to 1.5 pixels. To use it with Pi4 or VGGT-Omega, add `--set compute.attention=sampled` after it.

The estimate uses the first photo's oriented aspect ratio. Allow space for the depth maps, sparse model and fused cloud. Use `--max-images N` to try a smaller sample.

## Cameras

A camera here is one set of intrinsics that several images share.
With automatic sharing, photos share a camera when they have the same size and the same lens. The lens is read from EXIF: the lens model, the focal length, the digital zoom ratio and the 35 mm equivalent focal length.
Photos without any of these EXIF fields share a camera by subfolder.
After the feed-forward model has run, the command compares the predicted focal lengths within each shared camera.
When the largest is more than 1.15 times the smallest, it gives each of those images its own camera, prints one line that names the first photo and the count ("Split camera into 12 cameras ... possible zoom"), and lists them under `camera_splits` in `metrics.json`.
This happens with `--cameras auto`, the default or given, when neither a calibration nor a camera table is given. With another `--cameras` choice no camera is split and the command only warns ("Possible zoom near ..."). With a given calibration it neither splits nor warns.
`--cameras single` keeps one camera. It needs photos of one size and stops otherwise.

### Which camera model

The default for uncalibrated photos is PINHOLE. Bundle adjustment refines a shared focal length for both axes and the principal point. For photos straight from a phone or camera, try SIMPLE_RADIAL to account for lens distortion. A high registration count alone cannot tell you whether a lens model fits.

| Your images | What to pass |
|---|---|
| one phone or camera, fixed zoom | `--camera-model SIMPLE_RADIAL`, or nothing when the photos are already undistorted |
| several cameras, sorted into subfolders | `--cameras per-folder` (one per immediate parent folder and oriented size) |
| different lenses or exceptions within a folder | `--camera-table camera_of_image.txt` |
| camera groups already in a COLMAP model | `--camera-table sparse/0` (camera IDs only) |
| a zoom lens, or photos from many people | `--cameras per-image` |
| everything from one camera, whatever EXIF says (photos of one size) | `--cameras single` |
| pixels that are not square (fx and fy apart) | `--set camera.fx_fy=free`. This uses PINHOLE, without distortion |
| photos undistorted to a camera with its principal point at the image centre | `--set camera.principal_point=held` |
| a stronger lens distortion | `--camera-model RADIAL` (k1 and k2) |
| a fisheye lens | `--camera-model OPENCV_FISHEYE` |
| a calibration you trust | `--intrinsics sparse/0` or `--intrinsics cameras.txt` |

`--intrinsics` reads a COLMAP model folder, whose images are matched to yours by their path in the folder and their size, or a `cameras.txt` with one row for each camera of the run, matched to the cameras by image size and in sorted order.
A model folder sets the cameras itself, so it needs `--cameras auto`.
Known intrinsics are held fixed. Add `--set camera.refine_intrinsics=true` to refine them from there.

### Camera table

Leave camera sharing at `auto` and run
`dmap reconstruct photos --out result --camera-table camera_of_image.txt`.
Write one `<photo or folder/> <camera label> [MODEL]` per line, for example

```text
# relative to photos/
phone/ main SIMPLE_RADIAL
phone/wide/ wide RADIAL
phone/wide/corrected.jpg corrected PINHOLE
tripod/ fixed
```

A trailing slash includes all photos below that folder. The longest folder path wins.
An exact photo path overrides every folder. Use full relative paths with forward
slashes. Tables without folder rules still accept a unique basename. Fields split
on whitespace, so rename paths with spaces before using a table. Blank lines and
lines starting with `#` are ignored. Each selected photo needs a label and each
folder rule must match a selected photo, also after `--max-images` sampling.
Photos with the same label share one camera, so their oriented sizes and models
must agree. An omitted model takes `--camera-model`, otherwise PINHOLE. A table disables automatic zoom splits.

Choose PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV or OPENCV_FISHEYE. You can mix
the first three with tied focal lengths. DMap solves the richest radial model
and keeps unused distortion coefficients at zero. COLMAP gets each camera's own
model. For other combinations, use two runs or choose one common model.

## What comes out

Add `--save-initial` to also write the network's starting geometry in `initial/`.
It contains its own `sparse/0/`, depth maps, poses and, where fusion succeeds,
`points.ply`. A similarity fitted to registered camera centres aligns it with the
adjusted result. Both exports use the same registered views, sparse sampling and
match selection. This uses the existing forward pass. The option is off by default.

| File | What it holds |
|---|---|
| `sparse/0/` | a binary COLMAP model: cameras, registered images and a thinned coloured point cloud from the solved depths, at most 512 points an image. Each point lists the other images whose matches agree with it |
| `points.ply` | the fused coloured point cloud of all registered images. Not written for OPENCV_FISHEYE, which keeps the depth maps and `sparse/0/` |
| `depth/<photo>.npy` | for each registered image, the depth along the camera's z axis as float32, on the match grid (coarser than the photo). 0 marks a pixel without depth |
| `poses.npz` | `names`, and `world_from_cam` of the solve and `world_from_cam_init` of the feed-forward model, each (images, 12) |
| `metrics.json` | for each image whether it was registered, how many matches the solve explains and with how many neighbours. The registered and total counts, the camera splits, the number of fused points, and the solve's end: termination, iterations, first and final cost |
| `config.yaml` | reusable settings, including the camera sharing policy and chosen memory mode |
| `settings.json` | the method, the model, the weight files, the camera options, the loss and the orientation: which photos were turned and in which direction |
| `timings.json` | the final table, with stage times in seconds, milliseconds per directed pair, iterations, GPU and host peaks in bytes and registered and total photos |
| `images/` | the frames of a video |

Conventions:

- A row of `world_from_cam` is the rotation from camera to world, row by row (9 numbers), then the camera centre in the world (3 numbers).
- The camera axes are OpenCV's: x to the right, y down, z forward. COLMAP's model stores the inverse, camera from world, as COLMAP does.
- Pixel coordinates are COLMAP's: the centre of the first pixel is (0.5, 0.5).
- The scale of the world is the model's. It is not metric.
- Intrinsics are in the pixels of the original images, and the depth maps are in the orientation of the original photos.

The stage times overlap. `match_s` includes the trunk, graph, decoding and refinement. The graph time and image wait are already part of matching. `match_ms_per_pair` divides matching time by the directed pairs sent to refinement, including reverse pairs used to check matches. `wall_minus_prep_s` ends after bundle adjustment. `total_s` includes setup, model loading and exporting the reconstruction. The GPU peak counts PyTorch allocations since the start of the run. The host peak is the process high-water mark, so earlier requests can contribute in a long-lived Python process.

## When photos are not registered

The command leaves out a photo in two cases, and names it in one line each:

1. **Weak matches.** The cycle filter first drops the matches that do not agree in both directions. Before the solve, an image pair then counts as linked when at least 1/16 of the source image's match grid still has a confidence above 0.75. Photos outside the largest set of linked photos are left out ("Excluded IMG_0042.jpg (weak matches)").
2. **Poor reprojection.** After the solve, a pair needs as many matches that the solve explains within the last cap, 1/16 of a match grid, counted in both directions. Photos outside the largest set of such pairs are left out ("Excluded IMG_0042.jpg (poor reprojection)").

What helps:

- A photo of another scene in the folder is left out by design. Nothing to do.
- A photo with little overlap: add photos between it and the others.
- Photos of one scene in two parts: the larger part is kept. Add photos that connect the parts, or run each part on its own.
- A zoom lens or mixed cameras: pass `--cameras per-image`. A camera that the command shares by mistake makes good photos fit badly.
- The command stops with "No overlap": fewer than two photos are linked. Check that the folder holds one scene.
- If GPU memory runs out on photos, try `--set compute.attention=sampled` or reduce `--max-images`.

## From Python

Call `dmap.reconstruct()` with the same source and output paths.

```python
from dmap import reconstruct

result = reconstruct(
    "photos/",
    out="result/",
    config={"model": "pi4"},
    overrides={"ba.loss": "cauchy"},
    cameras="per-image",
    progress=print,
)
print(result.summary["registered"], "of", result.summary["total"], "images registered")
```

Use underscores in short flag names such as `camera_model` and `save_initial`. Pass a YAML path, mapping, `Config` or list of these as `config`. A complete config supplies every field, including an explicit `camera.sharing=auto`. A sparse mapping lets a video choose its single-camera default. The `overrides` argument accepts a dotted mapping or a list of `KEY=VALUE` strings.

The returned `Reconstruction` holds `poses` and `cameras` by image name, `points` and `colors` of the thinned cloud, and the run's `summary`. The files are the same as for the command line.
