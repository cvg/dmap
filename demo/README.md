# Local demo

A Gradio page for `dmap.pipeline.reconstruct`: photos or one short video in, a 3D view
of the fused cloud with its cameras, depth maps, the registration summary and a zip of
the output folder out. It runs on your own CUDA GPU and binds `127.0.0.1` only. It
uploads nothing and makes no public link. The same file also runs as a
[Hugging Face Space](#as-a-hugging-face-space).

## Install and run

Install dmap as the [installation guide](../docs/install.md#pi4) says, with the extras `match`, `pipeline`
and `pi4` and the model packages it lists, then the demo's packages:

```bash
pip install -r demo/requirements.txt
python demo/app.py --weights weights/
```

Then open http://127.0.0.1:7860. `DMAP_WEIGHTS=weights/` works in place of
`--weights` and `--port` picks another port.

The first request of each setting on a machine also compiles GPU kernels. Later requests load them from the disk caches. To compile them
before the first request, run once:

```bash
python demo/app.py --prebuild --weights weights/
```

It runs the default lens settings on synthetic photos of several shapes, compiles the
kernel variants that other photo sizes and counts select, and writes
`~/.cache/dmap/demo-prebuild.json`. At its start the server prints whether a request will compile kernels. A
change of the GPU's target, of the dmap, dsolve or dmap.matcher sources, of Triton or Torch,
or of Triton's cache folder (`TRITON_CACHE_DIR`) means compiling again, and the start
says so.

`--work DIR` (default: the system temporary folder) is where the server keeps one
`dmap-demo-*` folder. A run copies the photos it keeps there and writes its output
folder, 3D view and zip there. Those go once the page holds the results, or when an
abandoned run ends. The whole folder goes when the server stops, and a folder left by
a server that was killed goes at the next start. Nothing else in `DIR` is touched.
Gradio keeps its own copies of the uploads and of the results in its cache
(`GRADIO_TEMP_DIR`, default `gradio` in the temporary folder) and deletes those
older than an hour.

The weights folder holds the files of the main README's model table and the refiner
`romaomega.pth`. The page reports missing files and offers
only the models whose files are all there. `python -m dmap.matcher.weights list` names each file and its source.

## Folders and lenses

Choose individual files, a folder or one ZIP. Gradio 6.33.1 flattens a folder,
including its subfolders. **Use a ZIP to keep paths**, especially when two
cameras use the same filenames. Put the camera folders directly at the archive
root. The ZIP may contain JPEG, PNG, TIFF, WebP or HEIC/HEIF photos and one
optional `camera_of_image.txt` at the root. The file and total limits below
also apply to the unpacked members. Links and paths outside the archive are refused.

Choose `per-folder` for one camera per parent folder and oriented size. For more
control, leave sharing at `auto` and paste a table or supply the file with the
photos. For example, with two folders in a ZIP

```text
left/ main PINHOLE
right/ phone SIMPLE_RADIAL
```

The lens selector supplies the model for rows that omit it. See the
[camera table rules](../docs/own-images.md#camera-table). Check the groups and
first photos before running. The page always requests `--save-initial`. Switch
between **Network only** and **With DMap** above the cloud to compare the
aligned results without moving the view.

## Local examples

Example folders are trusted and the demo follows their symbolic links.
Pass `--examples DIR`. Each scene is one subfolder such as `DIR/door/`. Put its
title on the first line of `example.txt` and its licence and credit on the second.
Add a `photos/` folder, optionally with `camera_of_image.txt` inside it. The page shows
the first photo of each example, and a click on it runs the example with the current
settings. Upload photos or select **Your upload** to go back.

For instant viewing, put the complete output of a run with `--save-initial`
beside `example.txt` as `reconstruction/`, including `initial/`. The page shows
that result on selection, even without weights. For example, from the scene folder

```bash
dmap reconstruct photos --weights /path/to/weights --out reconstruction --save-initial
```

Only include files you intend to offer for download in the result folder.
No example photos are distributed here.

## The page

- Input: two or more photos, or one video (MP4, MOV, M4V, AVI, MKV or WebM) sampled at
  4 frames a second. Each file may hold up to 200 MB, and the photos a run keeps or its
  video up to 2,000 MB. Two photos with the same name both count: the second gets a
  `1_` prefix (or the next free number), and the progress says so.
- Settings: the model (Pi4 by default, also LoopMap or VGGT-Omega locally with their code and weights), the loss (`gnc` by default, or `cauchy`), the most images (40, at most
  500: larger sets are evenly thinned) and camera sharing (default uses `auto` on photos and `single` on video, or select `auto`, `single`, `per-folder` or
  `per-image`). The rest are the defaults of
  `dmap reconstruct`.
- Progress: the lines `reconstruct()` reports, as they come. One run holds the GPU at
  a time and later runs wait for it.
- Results: the fused cloud, thinned to at most 500,000 points, with one frustum per
  registered camera. The sparse points stand in when there is no fused cloud: fusion is
  skipped for OPENCV_FISHEYE, or it kept no point. Up to six depth maps (blue near, red far, black missing). The
  registered count, the cameras, zoom splits, photos turned for matching and the stage
  times. A zip of the output folder, whose files
  [What comes out](../docs/own-images.md#what-comes-out) lists.
- A refusal (one photo, unreadable files, no overlap, too much data) shows its text
  instead.
- The server hands out only these results. The uploads and the work folder are not
  served, and calls to its REST routes wait in the same queue as the page.

## As a Hugging Face Space

A Space sets `SYSTEM=spaces` and its name in `SPACE_ID`. With both, as Gradio tests it,
`app.py` differs in these ways. Nothing of this applies to the local command, also when
a shell has `SPACE_ID` set.

- It listens on `0.0.0.0`, where the Space's proxy expects it.
- At its start it installs Pi4's code without its dependencies (Pi4 pins an older torch),
  downloads the Pi4 weights, the refiner and our matcher, checks their sha256 and unpacks
  `kernels.tar.xz` when that file is beside it. A private matcher repository is read with
  the secret `HF_TOKEN`. The page offers Pi4 only.
- The reconstruction alone runs inside `@spaces.GPU`. Reading the photos, the 3D view, the
  depth images and the zip need no GPU time. The page starts at 30 images. Up to 200
  run on half of ZeroGPU's RTX PRO 6000 and more, up to 500, on all of it, where a second
  counts twice. A run asks for about twice the time it takes, and only the time it takes
  is counted. A closed page stops the run at its next progress line.
- The page names the paper, the code, the licences and what happens to the uploads. It
  shows the examples of the folder `examples/` beside `app.py`.

ZeroGPU has PyTorch up to 2.13 and no `torch.compile`, which the app leaves off. It gives
a GPU for one function call at a time, too short for `--prebuild`. So the kernels are
compiled ahead on another card of the same target (an RTX 5090 is `sm_120`, as the RTX PRO
6000 is) and shipped in `kernels.tar.xz`. They match only the same dmap and dsolve
sources and the same versions of Torch and Triton. Without a match the runs compile what
they lack, ask for 120 s, and the first ones can end before the kernels are done. The
compiled ones are kept, so the next run starts further on.
