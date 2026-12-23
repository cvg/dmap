# Reproduce the paper's pose results

Run these commands from the repository root after installing
[VGGT-Omega and its weights](../docs/install.md#vggt-omega). The weights folder needs
`vggt_omega_1b_512.pt`, `dmap_vggt_omega.pt` and `romaomega.pth`. Check each dataset's
terms before downloading it.

| Paper | Configuration | What to read in `summary.json` under `mean.ba` |
| --- | --- | --- |
| Table 1, ETH3D fast | [eth3d.yaml](configs/eth3d.yaml) | `auc@1`, `auc@3`, `auc@5`, `auc@30_unit_bins` |
| Table 1, ETH3D HR | [eth3d_hr.yaml](configs/eth3d_hr.yaml) | Same pose metrics, with a second refinement at twice the resolution |
| Table 2, Texture-Poor | [texturepoor.yaml](configs/texturepoor.yaml) | `auc@3`, `auc@5`, `auc@10` |
| Table 3, TUM RGB-D uncalibrated, rolling shutter | [tum.yaml](configs/tum.yaml) | `ate_cm` on raw frames |
| Table 3, TUM RGB-D calibrated, rolling shutter | [tum_cal.yaml](configs/tum_cal.yaml) | `ate_cm` on rectified frames |
| Table 4, ETH3D-SLAM | [eth3d_slam.yaml](configs/eth3d_slam.yaml) | `ate_cm` |

Each run saves its merged `config.yaml`, scores each scene and writes `summary.json`.
The score commands recompute those metrics from the saved poses without running the model.
Use a separate output directory per run. Rescoring reads all saved scenes there.
For a quick check, add `--scenes door` on ETH3D or `--scenes desk` on TUM to both
preparation and reconstruction. For a paper comparison, run the full set.

## Scoring

For photo collections, the relative pose error is the larger of the rotation error
and the translation direction error. The score is the area under the error curve as a
percentage, averaged over scenes or image sets. For video, it is the absolute trajectory
error in centimetres after similarity alignment, averaged over sequences.

GPU runs can differ in the last digits. Expect an AUC at most 0.1 percentage points below
the paper and a trajectory error at most 0.1 cm above it. ETH3D can be 0.2 points below,
because this code seeds the pair sampling per scene and the paper's run drew all scenes
from one random stream. Check the scene count before comparing means.

## ETH3D

Prepare the 25 high-resolution scenes with public poses once. Extraction requires
`py7zr` or the `7z` program. The two runs share the undistorted photos and estimate
one focal length per scene. Each scene starts pair sampling from `pairs.seed`,
so selecting a subset or changing the scene order leaves its graph unchanged.

```bash
python benchmarks/prep.py --config benchmarks/configs/eth3d.yaml --data-root data/eth3d
ETH=data/eth3d/eth3d_undistorted_uniform
python benchmarks/run.py --config benchmarks/configs/eth3d.yaml --data-root "$ETH" --weights weights --out results/eth3d
python benchmarks/score.py --config benchmarks/configs/eth3d.yaml --data-root "$ETH" --out results/eth3d
python benchmarks/run.py --config benchmarks/configs/eth3d_hr.yaml --data-root "$ETH" --weights weights --out results/eth3d_hr
python benchmarks/score.py --config benchmarks/configs/eth3d_hr.yaml --data-root "$ETH" --out results/eth3d_hr
```

## Texture-Poor

Download and extract `TexturePoorSfM_dataset.tar` from
[DetectorFreeSfM](https://github.com/zju3dv/DetectorFreeSfM/blob/main/DATASET_PREPARE.md).
Preparation links the extracted files and writes the calibration for each bag.
Keep the extracted directory in place. The run uses the [840 test bags](assets/texturepoor_test_bags.txt),
matches every pair and holds each image's intrinsics fixed.

```bash
python benchmarks/prep.py --config benchmarks/configs/texturepoor.yaml --raw TexturePoorSfM_dataset --data-root data/texturepoor
python benchmarks/run.py --config benchmarks/configs/texturepoor.yaml --data-root data/texturepoor --weights weights --out results/texturepoor
python benchmarks/score.py --config benchmarks/configs/texturepoor.yaml --data-root data/texturepoor --out results/texturepoor
```

## TUM RGB-D

One preparation writes both sets of frames for the nine Freiburg 1 sequences.
Both runs use every fourth frame and search for the readout time. The raw run
refines the camera and radial distortion. The rectified run holds calibration fixed.

```bash
python benchmarks/prep.py --config benchmarks/configs/tum.yaml --data-root data/tum
python benchmarks/run.py --config benchmarks/configs/tum.yaml --data-root data/tum/pool_s4 --weights weights --out results/tum
python benchmarks/score.py --config benchmarks/configs/tum.yaml --data-root data/tum/pool_s4 --out results/tum
python benchmarks/run.py --config benchmarks/configs/tum_cal.yaml --data-root data/tum/pool_s4u --weights weights --out results/tum_cal
python benchmarks/score.py --config benchmarks/configs/tum_cal.yaml --data-root data/tum/pool_s4u --out results/tum_cal
```

## ETH3D-SLAM

The eight sequences use every fourth frame, a shared pinhole camera with free
focal length and principal point, and a global shutter.

```bash
python benchmarks/prep.py --config benchmarks/configs/eth3d_slam.yaml --data-root data/eth3d_slam
python benchmarks/run.py --config benchmarks/configs/eth3d_slam.yaml --data-root data/eth3d_slam/pool_s4 --weights weights --out results/eth3d_slam
python benchmarks/score.py --config benchmarks/configs/eth3d_slam.yaml --data-root data/eth3d_slam/pool_s4 --out results/eth3d_slam
```

## Changing a run

Run `python benchmarks/run.py --help` for scene lists, warm-up and bundle
export. With `--keep-going`, failures leave any previous scene output
intact. The new summary includes only scenes scored in this run and the process exits
with status 1 if a scene failed.

Repeat `--config` to overlay files in order or use `--set` to change a setting.
A complete configuration from `dmap reconstruct` can follow the benchmark's own file:

```bash
python benchmarks/run.py --config benchmarks/configs/eth3d.yaml --config result/config.yaml --data-root "$ETH" --weights weights --out results/eth3d_mine
```

An `auto` in it keeps the benchmark's value. The benchmark reads its cameras and images
from the data, so grouping, calibration files, turning and a photo limit are refused.
On TUM add `--set video_chunks=null` for LoopMap or a leverage graph, and use the
configuration of a `--sequential` run.

The paper's runs use the Cauchy loss at 2 px. `--set ba.loss=gnc` solves with the first
stage of `ba.gnc_schedule`, then continues with the others at the readout time that the
first solve chose. Without a schedule in the files it takes the default one.

A saved graph uses `pairs: {rule: saved, graph_dir: graphs}` or
`--graph-dir graphs` with one `graphs/<scene>.npz` per scene. A change of graph rule
replaces its options. Scene lists in YAML are relative to `benchmarks/`.
The dataset, scoring, video chunks and readout search settings belong
to these scripts. Use [reconstruction](../docs/own-images.md) for your own images.
