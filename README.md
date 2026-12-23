<div align="center">

<h1>
  <img src="assets/dmap-light.png#gh-light-mode-only" alt="DMap" width="230">
  <img src="assets/dmap-dark.png#gh-dark-mode-only" alt="DMap" width="230">
  <br>
  Efficient Dense Matching and Bundle Adjustment<br>for Accurate 3D Reconstruction
</h1>

<p>
  <a href="https://xjiangan.github.io/">Xudong&nbsp;Jiang</a><sup>1</sup> ·
  <a href="https://www.linkedin.com/in/philipplindenberger/">Philipp&nbsp;Lindenberger</a><sup>1</sup> ·
  <a href="https://psarlin.com/">Paul-Edouard&nbsp;Sarlin</a><sup>2</sup> ·
  <a href="https://www.microsoft.com/en-us/research/people/sigallia/">Silvano&nbsp;Galliani</a><sup>3</sup>
  <br>
  <a href="https://www.microsoft.com/en-us/research/people/chvogel/">Christoph&nbsp;Vogel</a><sup>3</sup> ·
  <a href="https://sunghwanhong.github.io/">Sunghwan&nbsp;Hong</a><sup>1</sup> ·
  <a href="https://people.inf.ethz.ch/pomarc/">Marc&nbsp;Pollefeys</a><sup>1,3</sup>
</p>

<p>
  <sup>1</sup>ETH&nbsp;Zurich &emsp; <sup>2</sup>Google &emsp; <sup>3</sup>Microsoft&nbsp;Spatial&nbsp;AI&nbsp;Lab
  <br>
  <b>ICLR 2027</b>
</p>

[![Project page](https://img.shields.io/badge/Project-Page-ea580c)](https://dmap.observer/) [![Paper](https://img.shields.io/badge/Paper-arXiv-ea580c?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.35478) [![Demo](https://img.shields.io/badge/Demo-Hugging%20Face-ea580c?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/J0hnTitor/dmap) [![Weights](https://img.shields.io/badge/Weights-Hugging%20Face-ea580c?logo=huggingface&logoColor=white)](https://huggingface.co/ETH-CVG/dmap) [![License](https://img.shields.io/badge/License-Apache--2.0-64748b)](LICENSE)

*Fast dense matching and GPU bundle adjustment as tools for any 3D foundation model.*

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/before_after.jpg">
  <img src="https://github.com/cvg/dmap/releases/download/v0.1.0/dmap_before_after.webp" alt="Point clouds of an apartment, a room and a college, turning slowly. Each starts with Pi4, VGGT-Omega or LoopMap alone, where surfaces are blurred and many cameras are far off. DMap then sharpens the surfaces and moves the cameras close to the reference." width="95%">
</picture>

</div>

---

**DMap** turns a folder of photos or a video into camera poses, camera intrinsics and dense depth maps.
A feed-forward 3D model (LoopMap, Pi4 or VGGT-Omega) gives a first reconstruction in one pass, and a dense matcher that reads the same model's features matches every pixel into a few other views.
Dense bundle adjustment then refines poses, intrinsics and depths on all of these matches together, on the GPU.

<p align="center">
  <img src="assets/pipeline.jpg" alt="The pipeline. A: a frozen backbone gives cameras and depth. B: a looped adapter and light heads decode dense matches for each pair of the view graph. C: dense bundle adjustment refines cameras and depth." width="95%">
  <br>
  <em>The pipeline of the paper. <a href="docs/how-it-works.md">How it works</a> follows a scene through the code, step by step.</em>
</p>

## Quick start

You need Linux, an NVIDIA GPU, Python 3.12 or later, a CUDA build of PyTorch 2.13 or later and Triton 3.7 or later. The [installation guide](docs/install.md) lists the tested versions.

### 1. Install

```bash
git clone https://github.com/cvg/dmap
cd dmap
```

Then install one of the three feed-forward models with its weights, from this folder:

<details>
<summary><b>LoopMap</b></summary>

Request access to [facebook/loopmap](https://huggingface.co/facebook/loopmap) on Hugging Face and log in once approved.

```bash
pip install ./dsolve ".[match,pipeline,loopmap]"
pip install --no-deps "git+https://github.com/facebookresearch/loopmap@7f1723b2d8b5a0f3895d989c10513406e456e738"

python -m dmap.matcher.weights fetch loopmap --dest weights
python -m dmap.matcher.weights fetch dmap_loopmap --dest weights
python -m dmap.matcher.weights fetch romaomega --dest weights
```

</details>

<details>
<summary><b>Pi4</b></summary>

The weights need no access request.

```bash
pip install ./dsolve ".[match,pipeline,pi4]"
pip install --no-deps "git+https://github.com/yyfz/Pi4@ee0d1f041b3b7cf5a7164d23722ec03673eb2e67" \
    "git+https://github.com/JeffreyXiang/FlexGEMM@b2fadb29d41846c7981ade6801ffc689fae119cf"

python -m dmap.matcher.weights fetch pi4 --dest weights
python -m dmap.matcher.weights fetch dmap_pi4 --dest weights
python -m dmap.matcher.weights fetch romaomega --dest weights
```

</details>

<details>
<summary><b>VGGT-Omega</b></summary>

Accept the terms of [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) on Hugging Face and log in. The paper's tables use this model.

```bash
pip install ./dsolve ".[match,pipeline]"
pip install --no-deps "git+https://github.com/facebookresearch/vggt-omega@39a0cb8af88554f15ddcb5354cd52bde588fa014"

python -m dmap.matcher.weights fetch vggt_omega_1b_512 --dest weights
python -m dmap.matcher.weights fetch dmap_vggt_omega --dest weights
python -m dmap.matcher.weights fetch romaomega --dest weights
```

</details>

<details>
<summary><b>C compiler, GH200 and licences</b></summary>

- **C compiler and Python headers.** Triton compiles a small C module on first use. On Ubuntu run `sudo apt install gcc python3-dev`. The Pythons of conda and uv bring the headers.
- **GH200 and other ARM machines.** Install pycolmap from conda-forge before the `pip` commands ([how](docs/install.md#arm-linux-gh200)).
- **Licences.** Our code is Apache-2.0. The models, their weights and our matchers trained on their features have noncommercial licences ([weights and licences](docs/install.md#weights)).

</details>

### 2. Reconstruct

```bash
# A folder of photos, with its subfolders. --model is loopmap, pi4 or vggt-omega
dmap reconstruct photos/ --model loopmap --out result/ --weights weights/

# A video, sampled at 4 frames a second
dmap reconstruct walk.mp4 --model loopmap --out walk/ --weights weights/ --fps 4

# The same settings again, with one value changed
dmap reconstruct photos/ --out replay/ --config result/config.yaml --set ba.loss=cauchy
```

Photos and videos use the same settings. The output folder holds a COLMAP model (`sparse/0/`), the fused point cloud (`points.ply`), a depth map per image (`depth/`), the poses (`poses.npz`) and the settings of the run (`config.yaml`). The first run on a new card also builds GPU kernels, and later runs reuse them.

> [!TIP]
> **Photos straight from a phone or a camera** usually need `--camera-model SIMPLE_RADIAL`. The default is `PINHOLE`, without lens distortion, and the wrong model can ruin the poses ([camera guide](docs/own-images.md#which-camera-model)).

[Your own photos and videos](docs/own-images.md) covers cameras, memory, outputs and what to do when a photo is not registered. The [Python API](docs/own-images.md#from-python) takes the same settings, and the [local demo](demo/README.md) shows the result in your browser.

## Large scenes

[`examples/large_scene.yaml`](examples/large_scene.yaml) is for long videos and large photo collections. It samples the model's global attention more strongly than the default and refines the matches at a lower resolution. The bundle adjustment stays the same.

```bash
# Oxford Spires, consecutive frames of one camera
dmap reconstruct oxford-spires/frames/ --model loopmap --out oxford/ --sequential --config examples/large_scene.yaml

# Eyeful Tower, photos grouped by camera folder
dmap reconstruct eyeful-tower/apartment/ --model loopmap --out apartment/ --cameras per-folder --camera-model RADIAL \
    --config examples/large_scene.yaml
```

With `--model pi4` or `--model vggt-omega`, add `--set compute.attention=sampled`. The stronger sampling needs LoopMap.

## Documentation

| Guide | What it covers |
| --- | --- |
| [Installation and weights](docs/install.md) | tested versions, GH200, the three models, weight files and licences, kernel caches |
| [Your own photos and videos](docs/own-images.md) | settings, GPU memory, camera models, output files, Python API, photos that are not registered |
| [Benchmarks](benchmarks/README.md) | data, commands and scoring for the paper's tables |
| [Local demo](demo/README.md) | the viewer in your browser |
| [How it works](docs/how-it-works.md) | a scene from the images to the poses, with the module of each step |
| [Extend it](docs/extend.md) | another feed-forward model, the bundle adjustment on its own |
| [Third-party code and weights](THIRD_PARTY.md) | pinned commits and licences |
| [Notes for coding agents](AGENTS.md) | conventions and attribution |

## Reproduce the paper

<details>
<summary><b>The pose tables and their configurations</b></summary>

The scripts in [`benchmarks/`](benchmarks/README.md) prepare the data, run and score each pose table with VGGT-Omega.

| Benchmark | Paper table | Configuration | Metric |
| --- | --- | --- | --- |
| ETH3D fast, 25 scenes | Table 1 | [eth3d.yaml](benchmarks/configs/eth3d.yaml) | AUC@1, 3, 5 |
| ETH3D HR, 25 scenes | Table 1 | [eth3d_hr.yaml](benchmarks/configs/eth3d_hr.yaml) | AUC@1, 3, 5 |
| Texture-Poor, 840 image sets | Table 2 | [texturepoor.yaml](benchmarks/configs/texturepoor.yaml) | AUC@3, 5, 10 |
| TUM RGB-D, 9 sequences | Table 3 | [tum.yaml](benchmarks/configs/tum.yaml) | ATE in cm |
| TUM RGB-D calibrated, 9 sequences | Table 3 | [tum_cal.yaml](benchmarks/configs/tum_cal.yaml) | ATE in cm |
| ETH3D-SLAM, 8 sequences | Table 4 | [eth3d_slam.yaml](benchmarks/configs/eth3d_slam.yaml) | ATE in cm |

</details>

## Citation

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

Our code is under [Apache-2.0](LICENSE). The feed-forward models, their weights and our matcher weights have their own licences, and so do the datasets shown in the pictures ([THIRD_PARTY.md](THIRD_PARTY.md)).
