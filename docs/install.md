# Installation and weights

## Requirements

- Linux and an NVIDIA GPU. We ran the full command on the RTX 4090, the RTX 5090 and the GH200.
- Python >= 3.12, NumPy >= 2, a CUDA build of torch >= 2.13 and Triton >= 3.7.
- A C compiler and the Python headers, because Triton compiles a small C module on first use. On Ubuntu, `sudo apt install gcc python3-dev` installs both for the system's Python. The Pythons that conda and uv install bring the headers with them.

| torch | Triton | What we ran |
| --- | --- | --- |
| 2.14.1 (CUDA 13.0 build) | 3.8.0 | the full engine and its test suite, and LoopMap reconstructions on a GH200 |
| 2.15.0 (CUDA 13.2 build) | 3.9.0 | the full engine and its test suite, and a LoopMap reconstruction on a GH200 |
| 2.16.0 | 3.9.0 | a reconstruction with VGGT-Omega from a clean install, not the test suite |
| 2.13.0 | 3.7.1 | inference and the demo (Python 3.12), the newest PyTorch on Hugging Face ZeroGPU |

On the last stack dmap uses its fallbacks for an untested Triton, with a slower first launch and slower kernel builds.

### ARM Linux (GH200)

PyPI has no ARM Linux build of pycolmap, which the `pipeline` extra needs. Use a conda environment there and install pycolmap before the `pip` commands below:

```bash
conda install -c conda-forge pycolmap
```

## The code

```bash
git clone https://github.com/cvg/dmap
cd dmap
```

The repository holds two Python packages: dmap, and its solver dsolve in the folder `dsolve/`. Install both from the same checkout, with the extras of the model you want, as shown for each model. For the solver alone, run `pip install ./dsolve`. pip lists it as `pydsolve`, because `dsolve` on PyPI is another project. In Python it is `import dsolve`.

| Extra | What it adds |
| --- | --- |
| `match` | `huggingface_hub`, to fetch weights |
| `pipeline` | reading images and video, COLMAP files, and dsolve's sparse solver cuDSS |
| `loopmap` | `safetensors` for LoopMap's weights |
| `pi4` | `safetensors`, and Triton below 3.9 for FlexGEMM |
| `eth3d` | `py7zr`, to unpack ETH3D for the benchmarks |

## The models

dmap does not include the models' code. Install the pinned commit from its authors with `--no-deps`, because their packages ask for other versions of torch or NumPy. dmap checks the installed files against that commit before it runs them.

### LoopMap

Request access to [facebook/loopmap](https://huggingface.co/facebook/loopmap) and log in to Hugging Face once approved.

```bash
pip install ./dsolve ".[match,pipeline,loopmap]"
pip install --no-deps "git+https://github.com/facebookresearch/loopmap@7f1723b2d8b5a0f3895d989c10513406e456e738"

python -m dmap.matcher.weights fetch loopmap --dest weights
python -m dmap.matcher.weights fetch dmap_loopmap --dest weights
python -m dmap.matcher.weights fetch romaomega --dest weights
```

### Pi4

The weights need no access request. Pass `--model pi4` to `dmap reconstruct`.

```bash
pip install ./dsolve ".[match,pipeline,pi4]"
pip install --no-deps "git+https://github.com/yyfz/Pi4@ee0d1f041b3b7cf5a7164d23722ec03673eb2e67" \
    "git+https://github.com/JeffreyXiang/FlexGEMM@b2fadb29d41846c7981ade6801ffc689fae119cf"

python -m dmap.matcher.weights fetch pi4 --dest weights
python -m dmap.matcher.weights fetch dmap_pi4 --dest weights
python -m dmap.matcher.weights fetch romaomega --dest weights
```

### VGGT-Omega

The model of the paper's tables. Accept the terms of [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) and log in to Hugging Face first. Pass `--model vggt-omega` to `dmap reconstruct`.

```bash
pip install ./dsolve ".[match,pipeline]"
pip install --no-deps "git+https://github.com/facebookresearch/vggt-omega@39a0cb8af88554f15ddcb5354cd52bde588fa014"

python -m dmap.matcher.weights fetch vggt_omega_1b_512 --dest weights
python -m dmap.matcher.weights fetch dmap_vggt_omega --dest weights
python -m dmap.matcher.weights fetch romaomega --dest weights
```

## Weights

Nothing is downloaded at run time. `fetch` downloads a file and checks it, `list` prints every file with its size, source and licence, and `verify` checks a file you already have.

```bash
python -m dmap.matcher.weights list
python -m dmap.matcher.weights verify weights/romaomega.pth
```

| Model | Files in `weights/` | `NAME` to fetch | Access | Licence |
| --- | --- | --- | --- | --- |
| LoopMap | `loopmap.safetensors`, `dmap_loopmap.pt` | `loopmap`, `dmap_loopmap` | [on request](https://huggingface.co/facebook/loopmap) | FAIR Noncommercial Research License |
| Pi4 | `model.safetensors`, `dmap_pi4.pt` | `pi4`, `dmap_pi4` | [open](https://huggingface.co/yyfz233/Pi4) | CC BY-NC 4.0 |
| VGGT-Omega | `vggt_omega_1b_512.pt`, `dmap_vggt_omega.pt` | `vggt_omega_1b_512`, `dmap_vggt_omega` | [after accepting its terms](https://huggingface.co/facebook/VGGT-Omega) | FAIR Noncommercial Research License |
| all | `romaomega.pth` | `romaomega` | open | MIT |

The `dmap_*.pt` files are our matchers, on Hugging Face at [ETH-CVG/dmap](https://huggingface.co/ETH-CVG/dmap). They hold only the parts we trained. They are trained on the models' features and carry the same terms. [THIRD_PARTY.md](../THIRD_PARTY.md) has the exact revisions and the licence notices.

## Kernel caches

The first run on a new card builds GPU kernels and keeps them under your home folder. On a cluster, move them to a scratch disk:

```bash
export DMAP_CACHE_DIR=/scratch/$USER/dmap_cache
export TRITON_CACHE_DIR=/scratch/$USER/triton_cache
```
