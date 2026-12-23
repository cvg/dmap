# Third-party code and weights

dmap's wheel and this repository contain no noncommercial-licensed code and no model weights. The model front end
(`src/dmap/matcher`, used by `dmap.pipeline`) reads code and weights that are installed and downloaded separately, under
their own licences, listed here. Every trunk backend and every
weights file has its row.

## Trunk backends

A backend's upstream model package is installed beside dmap, pinned by commit, and imported only inside the backend's
functions (`src/dmap/matcher/backends/`); its sources are checked against a sha256 manifest before use.

| backend | upstream code | code licence | weights | weights licence |
|---|---|---|---|---|
| `vggt_omega` | [facebookresearch/vggt-omega](https://github.com/facebookresearch/vggt-omega) at `39a0cb8af88554f15ddcb5354cd52bde588fa014`, installed with `pip install --no-deps "git+https://github.com/facebookresearch/vggt-omega@39a0cb8af88554f15ddcb5354cd52bde588fa014"` | FAIR Noncommercial Research License (the repository's `LICENSE`); `models/layers/*` also carry DINOv3 License Agreement headers | `vggt_omega_1b_512.pt`, Hugging Face [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) (gated) | FAIR Noncommercial Research License |
| `pi4` | [yyfz/Pi4](https://github.com/yyfz/Pi4) at `ee0d1f041b3b7cf5a7164d23722ec03673eb2e67` and its sparse-convolution dependency [JeffreyXiang/FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) at `b2fadb29d41846c7981ade6801ffc689fae119cf` (pure Triton, no CUDA build), installed with `pip install --no-deps "git+https://github.com/yyfz/Pi4@ee0d1f041b3b7cf5a7164d23722ec03673eb2e67" "git+https://github.com/JeffreyXiang/FlexGEMM@b2fadb29d41846c7981ade6801ffc689fae119cf"` | Pi4: CC BY-NC 4.0 (the repository's `LICENSE`, `LICENSE_MODEL`, `NOTICE`); FlexGEMM: MIT (the repository's `LICENSE`) | `model.safetensors`, Hugging Face [yyfz233/Pi4](https://huggingface.co/yyfz233/Pi4) | CC BY-NC 4.0 |
| `loopmap` | [facebookresearch/loopmap](https://github.com/facebookresearch/loopmap) at `7f1723b2d8b5a0f3895d989c10513406e456e738`, installed with `pip install --no-deps "git+https://github.com/facebookresearch/loopmap@7f1723b2d8b5a0f3895d989c10513406e456e738"` and the `loopmap` extra (`safetensors`) | FAIR Noncommercial Research License (the repository's `LICENSE`) | `loopmap.safetensors`: `model.safetensors` of Hugging Face [facebook/loopmap](https://huggingface.co/facebook/loopmap) (gated), renamed | FAIR Noncommercial Research License |

Why `--no-deps`: upstream pins `numpy<2`; at run time the backend needs only torch and numpy, which dmap already
requires. VGGT-Omega is not a dmap extra because a PyPI distribution cannot depend on a git reference.
Pi4 pins torch 2.12.1 and Triton 3.7.1, so it too is installed `--no-deps` and runs on dmap's torch.
LoopMap's `pyproject.toml` asks for more than its model code imports: the `loopmap` backend needs torch, numpy and
safetensors (the `loopmap` extra). It runs on photo collections and, in one forward over
the whole sequence, on video.

## Code in this repository derived from third-party code

| file | derived from | licence |
|---|---|---|
| `src/dmap/matcher/refiner.py` | RoMaV2 ([Parskatt/RoMaV2](https://github.com/Parskatt/RoMaV2) @ `95c9968`: `refiner.py`, `features.py`, `local_correlation.py`, `romav2.py`), the refiner of the RoMa-Omega release | MIT, Copyright (c) 2025 Johan Edstedt; the full notice is in the file's header |
| `src/dmap/matcher/refiner.py` (`_VGG_E`, `_vgg19_bn_features`) | the VGG19-BN layer table of torchvision's `vgg.py` (configuration "E"), rebuilt so that torchvision is not needed | BSD-3-Clause (torchvision) |
| `src/dmap/matcher/local_corr.py` | none: our Triton kernel, with the tensor contract of RoMa's CUDA `local_corr` | dmap's |
| `src/dmap/matcher/asap3r/` (`improved_kernels.py`, `improved_attention.py`) | ASAP-3R ([ry-lu/asap3r](https://github.com/ry-lu/asap3r) @ `68ef588`), vendored: the sampled global attention of the trunk numerics `asap3r` (`src/dmap/matcher/backends/numerics.py`); changes listed in its `__init__.py` | MIT, Copyright (c) 2026 The ASAP-3R Authors; the full notice is in `src/dmap/matcher/asap3r/__init__.py` |

The layer table taken from torchvision is under this licence:

> BSD 3-Clause License
>
> Copyright (c) Soumith Chintala 2016,
> All rights reserved.
>
> Redistribution and use in source and binary forms, with or without
> modification, are permitted provided that the following conditions are met:
>
> * Redistributions of source code must retain the above copyright notice, this
>   list of conditions and the following disclaimer.
>
> * Redistributions in binary form must reproduce the above copyright notice,
>   this list of conditions and the following disclaimer in the documentation
>   and/or other materials provided with the distribution.
>
> * Neither the name of the copyright holder nor the names of its
>   contributors may be used to endorse or promote products derived from
>   this software without specific prior written permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
> AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
> IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
> DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
> FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
> DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
> SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
> CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
> OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
> OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

The looped adaptor, heads and decode (`src/dmap/matcher/{adaptor,heads,decode,matcher}.py`) are ours. The adaptor runs
blocks the trunk backend builds from its own upstream package (`Trunk.layout()`); no upstream code is copied. So does
Pi4's loop (`src/dmap/matcher/backends/pi4.py`, `Pi4LoopedAdaptor`), which calls Pi4's own block and time-gate modules.
The LoopMap backend (`src/dmap/matcher/backends/loopmap.py`) is ours too: it calls LoopMap's own `LoopMap.forward`, its
pose decode and its block module, and copies none of LoopMap's code.

## Weights files

`python -m dmap.matcher.weights list` prints the registry (`src/dmap/matcher/weights.py`): size, sha256, source and licence of
every file. Nothing is downloaded at run time; `python -m dmap.matcher.weights fetch NAME --dest DIR` fetches a
file and checks its sha256 (a gated Hugging Face file with the user's own token).

| file | source | licence |
|---|---|---|
| `vggt_omega_1b_512.pt` | Hugging Face `facebook/VGGT-Omega`, revision `1041e80fc0e911235d3426b0a3d9a81075111a53` (gated) | FAIR Noncommercial Research License |
| `model.safetensors` | Hugging Face `yyfz233/Pi4`, revision `85d14bbed019398a5841af5b1cec54fae1f5ca9e` (Pi4's weights; the `pi4` registry entry) | CC BY-NC 4.0 |
| `dmap_pi4.pt` | Hugging Face `ETH-CVG/dmap`: our matcher for Pi4 | CC BY-NC 4.0: trained on frozen Pi4 tokens with the adaptor initialised from Pi4's geometry-decoder blocks, a derivative of the Pi4 weights |
| `loopmap.safetensors` | Hugging Face `facebook/loopmap`, revision `d589868d43a94fa8fa4a319ecc423726b85bea34` (gated), its `model.safetensors` kept under this name (Pi4's file has that name) | FAIR Noncommercial Research License |
| `dmap_loopmap.pt` | Hugging Face `ETH-CVG/dmap`: our matcher for LoopMap | FAIR Noncommercial Research License: trained on frozen LoopMap tokens with the adaptor initialised from LoopMap block 17, treated as a derivative of the LoopMap weights |
| `dmap_vggt_omega.pt` | Hugging Face `ETH-CVG/dmap`: our matcher for VGGT-Omega, the paper's | FAIR Noncommercial Research License: trained on frozen VGGT-Omega tokens with the adaptor initialised from VGGT-Omega block 17, treated as a derivative of the VGGT-Omega weights |
| `romaomega.pth` | the RoMa-Omega release, `https://github.com/davnords/storage/releases/download/romaomega/romaomega.pth` | MIT, the licence of the [RoMa-Omega code](https://github.com/davnords/RoMa-Omega) and of the [repository that hosts the file](https://github.com/davnords/storage) |

## Pictures

The README's pictures show our results on these datasets. They are not under Apache-2.0:
the animation (`dmap_before_after.webp` of release v0.1.0), `before_after.jpg` and `pipeline.jpg` as a whole are under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

| picture | scene | dataset | licence of the dataset |
|---|---|---|---|
| the animation and `assets/before_after.jpg` | apartment | [Eyeful Tower](https://github.com/facebookresearch/EyefulTower), Copyright (c) Meta Platforms, Inc. and affiliates | MIT |
| the animation and `assets/before_after.jpg` | freiburg1_room | [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), Sturm et al. | CC BY 4.0 |
| the animation and `assets/before_after.jpg` | Keble College | [Oxford Spires](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/), Tao et al. | CC BY-NC-SA 4.0 |
| `assets/pipeline.jpg` | facade | [ETH3D](https://www.eth3d.net), Schöps et al. | CC BY-NC-SA 4.0 |

The animation and `before_after.jpg` are rendered with the interactive viewer of our [project page](https://dmap.observer/).
The design of the interactive viewer was inspired by the [ZIPP project page](https://xth430.github.io/zipp/).

## Libraries installed as dependencies

| library | installed by | licence |
|---|---|---|
| NVIDIA cuDSS, the wheel `nvidia-cudss-cu13==0.8.0.10` with its bindings `nvmath-python==1.0.0` | the `cudss` extra of dsolve, which dmap's `pipeline` extra includes on Linux | cuDSS: NVIDIA's licence agreement for its math libraries SDKs (proprietary, the wheel's `LICENSE.txt`, `LicenseRef-Nvidia-cuDSS-License`). nvmath-python: Apache-2.0 |

pip installs cuDSS from NVIDIA's wheel. This repository does not ship any of its files.
