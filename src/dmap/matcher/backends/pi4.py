# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The Pi4 trunk: ONE forward over a view set gives the matcher's tokens and the initial
geometry.

Pi4's code and weights are under CC BY-NC 4.0 and are not part of dmap.matcher. The upstream
package and the sparse-convolution package it imports (FlexGEMM, pure Triton at this
commit: no CUDA build) are installed beside dmap.matcher, pinned by commit (`--no-deps`:
upstream pins torch 2.12.1 and Triton 3.7.1; this backend runs on the interpreter's
own):

    pip install --no-deps "git+https://github.com/yyfz/Pi4@ee0d1f041b3b7cf5a7164d23722ec03673eb2e67"
    pip install --no-deps "git+https://github.com/JeffreyXiang/FlexGEMM@b2fadb29d41846c7981ade6801ffc689fae119cf"

and imported only inside this module's functions, after their sources are checked
(`SOURCES`, `FLEX_GEMM_TREE`; another commit is refused by name). This module is ours.

`Pi4`: the input keeps the aspect with LONG_SIDE px on the long side, each side rounded
to the patch (16): Pi4's own `pi4.io.load_images` rule and the matcher's training
geometry (`longside_grid`, long side 512). `run` is Pi4's documented forward
(`Pi4.forward` without tracking: encoder, geometry decoder, point head with the sparse
depth refiner, camera head). The tokens are the output of the geometry decoder's readout
block (`geometry.readout`, a forward hook): N_SPECIAL register tokens, then the patch
grid; their positions are the readout's RoPE positions. The init:
- world_from_cam: `camera_poses` (camera to world, OpenCV axes);
- depth: z of the refined `local_points`; depth_conf: `confidence` (a probability: the
  BA divides each view's by its median);
- K: Pi4 predicts a ray per pixel, not a camera. Each view's K is the least-squares
  pinhole of its rays with the principal point at the image centre (pixel centres at c +
  0.5), fx and fy apart (`ray_intrinsics`); a predicted-K preset then makes it square
  and shares it, as it does VGGT-Omega's.
`metric_scale` is not applied: poses and depth stay in Pi4's native scale. `tokens`
alone is the matcher's training forward (`Pi4Backbone.forward`): the encoder and the
geometry decoder under bf16 autocast, no heads.

The matcher's adaptor (`Pi4LoopedAdaptor`, the layout's `adaptor`) is the training run's
looped Pi4 adapter: x <- x + prelude(x); then k steps on linspace(0, 1, k), each Pi4's
frame block over every view (RoPE) and its global block over the view set, with the
gains (attention, MLP, stream) = (a / k * donor_a, m / k * donor_m, 1 + o / k): (a, m,
o) an interval gate of the step (`IntervalGate.raw`), the donor Pi4's own decoder time
gate at its last step (DONOR_STEP), formed by the trunk's frozen gate modules under bf16
autocast at each call, as in training. The tap is the last step's output (1024
channels).

"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
from pathlib import Path

import torch
from torch import nn

from dmap.pipeline.frontend import AdaptorLayout, InitGeometry, TrunkTokens

from ..adaptor import IntervalGate
from ..weights import check_file
from . import UpstreamMissing
from . import numerics as trunk_numerics

COMMIT = "ee0d1f041b3b7cf5a7164d23722ec03673eb2e67"
FLEX_GEMM_COMMIT = "b2fadb29d41846c7981ade6801ffc689fae119cf"
INSTALL = (
    f'pip install --no-deps "git+https://github.com/yyfz/Pi4@{COMMIT}" '
    f'"git+https://github.com/JeffreyXiang/FlexGEMM@{FLEX_GEMM_COMMIT}"'
)
#: sha256 of every upstream file `import pi4` loads, at COMMIT
SOURCES = {
    "__init__.py": "628791e3981e747477d8c5f8b7e1671e7bd6f46e593e5dc135ea4bfe840db074",
    "models/__init__.py": (
        "8721d084fe44386f8eb274d69f5ffbc24b950d5a6fb24c45304c72258a39bc2b"
    ),
    "models/pi4.py": "7a22edf52b4fc8f9829491ed81a4ffca27f4541e03b4c11998c4b5c7f55cd9e2",
    "models/encoder.py": (
        "d61b7f99c5e169818c51a3c4ce74ae411c2e5949033f57526b314ab446632d75"
    ),
    "models/decoder.py": (
        "93a7168e3bec63326d6345ec3690fcfb2929835d5ce6c5a1bf3c9d81fb15f0a5"
    ),
    "models/layers.py": (
        "c2c6d9d3f656ac0f938cec840c12aa4892be1e41c4fcb738199ca7c0de5c636d"
    ),
    "models/refiner.py": (
        "2f8e8883a32ed4229e908379e2318e2a94b62f23ed79547ee321b35671c72e06"
    ),
    "models/heads/__init__.py": (
        "b5ae44e921df44cef17e41a5515ed9a2a1016ec55d2192291c3ebd3c97344e73"
    ),
    "models/heads/camera.py": (
        "931087fb1732b34ad2a0642d5862b7c71a8685a45d9daa618f48acb0eac45cf9"
    ),
    "models/heads/metric.py": (
        "6c3ce6d99f90b37dfe9b55511872658d417764f8bb0af5c4f6edc58299498abd"
    ),
    "models/heads/motion.py": (
        "6bb6974187be25db662fb6cf191495a11bcfbd218f0e2ce1608836dc3845ba1c"
    ),
    "models/heads/point.py": (
        "d50bfe7856cf9b0b5c81cac6ea9e2fadfc70c66b6681d1bfcfabcc9a6065f55c"
    ),
    "models/heads/tracking.py": (
        "fa235177a40905c737baf457b2e3735d115703ef6c1522376b842510036caaad"
    ),
}
#: `tree_sha256` of the installed flex_gemm package (its .py files) at FLEX_GEMM_COMMIT
FLEX_GEMM_TREE = "ac9c46eeb931b49f1eb17b00a564dd3f9b85d34382d5fd1c6fea4c56a2d67271"
LONG_SIDE = 512  # px on the long side of Pi4's input (its default; the training's)
N_SPECIAL = 5  # register tokens ahead of the patch grid
DONOR_STEP = 15  # the decoder time-gate step the adaptor's gains are scaled by
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def tree_sha256(root: Path) -> str:
    """One digest of a package's .py files: their relative paths and contents,
    sorted."""
    h = hashlib.sha256()
    for f in sorted(Path(root).rglob("*.py")):
        rel = f.relative_to(root).as_posix().encode()
        h.update(rel + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def _package_root(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise UpstreamMissing(f"the Pi4 backend needs the package {name}: {INSTALL}")
    return Path(spec.submodule_search_locations[0])


@functools.cache
def upstream():
    """The pinned upstream package `pi4`, its sources and FlexGEMM's checked first."""
    root = _package_root("pi4")
    bad = [
        f
        for f, h in SOURCES.items()
        if not (root / f).is_file()
        or hashlib.sha256((root / f).read_bytes()).hexdigest() != h
    ]
    if bad:
        raise UpstreamMissing(
            f"pi4 at {root} is not commit {COMMIT[:7]} (these files differ: {bad}): "
            f"{INSTALL}"
        )
    fg = _package_root("flex_gemm")
    if tree_sha256(fg) != FLEX_GEMM_TREE:
        raise UpstreamMissing(
            f"flex_gemm at {fg} is not commit {FLEX_GEMM_COMMIT[:7]} (its .py tree "
            f"differs): {INSTALL}"
        )
    import pi4

    return pi4


def ray_intrinsics(local_points: torch.Tensor) -> torch.Tensor:
    """local_points [N, H, W, 3] (camera frame) -> K [N, 3, 3] fp32 in input pixels:
    per view the pinhole whose principal point is the image centre and whose fx (fy)
    best maps the rays' x / z (y / z) to the pixel centres' offsets from it, in least
    squares over the pixels with z > 0 (fp64, on the points' device)."""
    N, H, W, _ = local_points.shape
    p = local_points.double()
    z = p[..., 2]
    ok = torch.isfinite(p).all(-1) & (z > 0)
    if not bool(ok.flatten(1).any(1).all()):
        raise ValueError("ray_intrinsics: a view has no point in front of the camera")
    zs = torch.where(ok, z, 1.0)
    rx = torch.where(ok, p[..., 0] / zs, 0.0)
    ry = torch.where(ok, p[..., 1] / zs, 0.0)
    f64 = {"device": p.device, "dtype": torch.float64}
    du = (torch.arange(W, **f64) + 0.5 - W / 2)[None, None, :]
    dv = (torch.arange(H, **f64) + 0.5 - H / 2)[None, :, None]
    fx = (rx * du).sum((1, 2)) / (rx * rx).sum((1, 2))
    fy = (ry * dv).sum((1, 2)) / (ry * ry).sum((1, 2))
    K = torch.zeros(N, 3, 3, **f64)
    K[:, 0, 0], K[:, 1, 1] = fx, fy
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = W / 2, H / 2, 1.0
    return K.float()


def geometry(out: dict, geometry_device: str | None) -> InitGeometry:
    """Pi4's outputs of one forward (batch 1) -> the init (module docstring), computed
    on `geometry_device` (None: the outputs' device)."""
    lp, poses, conf = (
        out[k][0] for k in ("local_points", "camera_poses", "confidence")
    )
    if geometry_device is not None:
        lp, poses, conf = (t.to(geometry_device) for t in (lp, poses, conf))
    return InitGeometry(
        world_from_cam=poses.float(),
        K=ray_intrinsics(lp),
        depth=lp[..., 2].contiguous(),
        depth_conf=conf.float(),
    )


def _attend(block, x, pos):
    return block.attn(x, pos)


LEAN_VIEWS = 16  # views a chunk of the lean forward's per-view steps
LEAN_TOKENS = 1 << 16  # tokens a chunk of its global block's per-token steps


def _lean(m, images, numerics, pos, geometry_device=None):
    """Pi4.forward's tap and geometry by the lean forward (numerics "lean"):
    upstream's ops in its order, the encoder, the decoder's frame and readout blocks
    and the point and camera heads by LEAN_VIEWS views, its global block by
    numerics.lean_global through the binding apply_pi4 made (its q, k, v and attention:
    asap3r; unbound: stock q, k, v and SDPA). "offload": the
    stream waits in pinned host memory. -> (the tap [N, T, C] on the host; poses
    [N, 4, 4], K [N, 3, 3] (computed on `geometry_device`, None: the model's), depth,
    conf [N, H, W])."""
    enc, dec = m.encoder, m.geometry_decoder
    dev = dec.register_tokens.device
    N, _, H, W = images.shape
    T, C = pos.shape[1], dec.register_tokens.shape[-1]
    spans = [(a, min(N, a + LEAN_VIEWS)) for a in range(0, N, LEAN_VIEWS)]
    if "offload" in numerics:
        x = torch.empty((N, T, C), pin_memory=True)
    else:
        x = torch.empty((N, T, C), device=dev)
    mean = torch.tensor(MEAN, device=dev).reshape(1, 1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).reshape(1, 1, 3, 1, 1)
    geo = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for a, b in spans:
            t = enc(((images[a:b].to(dev)[None].float() - mean) / std).flatten(0, 1))
            reg = dec.register_tokens.expand(1, b - a, -1, -1).reshape(b - a, -1, C)
            x[a:b] = torch.cat((reg, t), dim=1)
        for i in range(len(dec.frame_gates.encoding)):
            fg = dec.frame_gates(i, N)
            for a, b in spans:
                x[a:b] = dec.frame_block(x[a:b].to(dev), pos[a:b], gates=fg[:, a:b])
            gg = dec.global_gates(i, 1).to(x.dtype).reshape(-1)
            trunk_numerics.lean_global(dec.global_block, x.view(-1, C), LEAN_TOKENS, gg)
        for a, b in spans:
            g = dec.readout(x[a:b].to(dev), pos[a:b])
            with torch.autocast("cuda", enabled=False):
                pts, cf = [], []
                for t in g[:, N_SPECIAL:].split(1):
                    rays, log_depth, c, feat = m.point_head(t, H, W)
                    coarse = log_depth.exp().clamp_min(1e-6).log()
                    pts.append(m.depth_refiner(rays, coarse, feat))
                    cf.append(c)
                lp = torch.cat(pts).reshape(b - a, H, W, 3)
                cam = m.camera_head(g, pos[a:b]).reshape(b - a, 4, 4)
                c = torch.cat(cf).reshape(b - a, H, W).sigmoid()
                gd = dev if geometry_device is None else geometry_device  # geometry()'s
                K = ray_intrinsics(lp.to(gd))
                geo.append([v.cpu() for v in (cam, K, lp[..., 2], c)])
            x[a:b] = g
    return x.cpu(), [torch.cat(t) for t in zip(*geo)]


class Pi4LoopedAdaptor(nn.Module):
    """The looped Pi4 adaptor (module docstring) on the layout's two blocks; `donor(b,
    n)`: the trunk's (frame, global) decoder gates at DONOR_STEP."""

    def __init__(self, layout: AdaptorLayout, dim: int, k: int, *, donor):
        super().__init__()
        scopes = tuple(s for s, _, _ in layout.steps)
        if scopes != ("frame", "global"):
            raise ValueError(f"Pi4LoopedAdaptor: steps {scopes}, want (frame, global)")
        self.k = int(k)
        self.frame_block, self.global_block = (b for _, b, _ in layout.steps)
        self.gate_frame, self.gate_inter = IntervalGate(dim), IntervalGate(dim)
        self.prelude = nn.Linear(dim, dim)
        self._donor = donor  # the trunk's frozen modules: not this module's state

    @staticmethod
    def _gains(interval, donor, tp, k):
        raw = interval.raw(tp).reshape(3, 1, 1, -1) / k
        attn, mlp, stream = raw.unbind()
        return torch.stack(
            torch.broadcast_tensors(attn * donor[0], mlp * donor[1], 1 + stream)
        )

    def lean_steps(self, n: int, pos, device, dtype):
        """forward's loop step by step, for DenseMatcher's lean path over `n` views
        (`LoopedAdaptor.lean_steps`; the tap is the last step's output)."""
        pos, k = pos.to(device), self.k
        yield -1, "frame", lambda x, a, b: x + self.prelude(x), False
        ts = torch.linspace(0.0, 1.0, k, device=device)
        frame_donor, global_donor = self._donor(1, n)
        for i in range(k):
            tp = torch.stack((ts[i], ts[min(i + 1, k - 1)])).reshape(1, 2)
            g = self._gains(self.gate_frame, frame_donor, tp, k)
            step = lambda x, a, b, g=g: self.frame_block(x, pos[a:b], gates=g[:, a:b])
            yield i, "frame", step, False
            g = self._gains(self.gate_inter, global_donor, tp, k).to(dtype)
            yield i, "global", (self.global_block, g.reshape(-1)), False

    def forward(self, x: torch.Tensor, pos) -> torch.Tensor:
        """x [N, T, C], the readout tokens of one forward; pos their RoPE positions ->
        the tap [N, T, C]."""
        N, T, C = x.shape
        k = self.k
        x = x + self.prelude(x)
        ts = torch.linspace(0.0, 1.0, k, device=x.device)
        frame_donor, global_donor = self._donor(1, N)
        for i in range(k):
            tp = torch.stack((ts[i], ts[min(i + 1, k - 1)])).reshape(1, 2)
            frame = self._gains(self.gate_frame, frame_donor, tp, k)
            inter = self._gains(self.gate_inter, global_donor, tp, k)
            x = self.frame_block(x.reshape(N, T, C), pos, gates=frame)
            x = self.global_block(x.reshape(1, N * T, C), gates=inter)
            x = x.reshape(N, T, C)
        return x


class Pi4(torch.nn.Module):
    """The Pi4 model (`model.safetensors`) on `device`; a `SharedForward` (module
    docstring). Its global blocks always attend across the view set."""

    name = "pi4"
    TRUNK_FILE = "model.safetensors"
    MATCHER_FILE = "dmap_pi4.pt"
    patch = 16
    dim = 1024
    upstream = staticmethod(upstream)
    # the refiner canvas is VGGT-Omega's: Pi4 refined on its own canvas trailed it on
    # ETH3D, TUM and ETH3D-SLAM
    canvas_trunk = "dmap.matcher.backends.vggt_omega:VGGTOmega"

    def __init__(
        self,
        weights: str | Path,
        *,
        device: str = "cuda",
        verify: bool = False,
        numerics=(),
        sample_fraction=None,
    ):
        super().__init__()
        fraction = trunk_numerics.check_fraction(sample_fraction, numerics)
        pi4 = upstream()
        check_file(weights, sha256=verify)
        m = pi4.Pi4.from_pretrained(str(weights))  # strict, on the CPU
        stride = tuple(int(s) for s in m.encoder.patch_embed.stride)
        if stride != (self.patch, self.patch):
            raise ValueError(
                f"{weights}: patch {stride}, this backend reads {self.patch}"
            )
        n_special = int(m.geometry_decoder.register_tokens.shape[-2])
        if n_special != N_SPECIAL:
            raise ValueError(f"{weights}: {n_special} register tokens, not {N_SPECIAL}")
        self.m = m.to(device).eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.n_special = N_SPECIAL
        self._cap = None
        self.m.geometry_decoder.readout.register_forward_hook(self._grab)
        # the trunk numerics switches (numerics.py), off by default
        self.numerics = trunk_numerics.check(numerics)
        self._numerics_state = trunk_numerics.State()
        self._numerics_state.sample_fraction = fraction
        self.numerics_applied = (
            trunk_numerics.apply_pi4(
                self.m, self.numerics, self._numerics_state, N_SPECIAL
            )
            if self.numerics
            else {}
        )

    def host_bytes(self, n: int, hw) -> int:
        """The host bytes of the lean forward (numerics "lean") and its view
        caches over n views of an hw input at their peak, for the host admission: the
        tap (float32), the view caches' host copy of the stream and the global block's
        q beside it ("offload", counted float32) and the depth and confidence. 0
        without "lean"."""
        if "lean" not in self.numerics:
            return 0
        s = n * (N_SPECIAL + (hw[0] // self.patch) * (hw[1] // self.patch)) * self.dim
        return 4 * s * (3 if "offload" in self.numerics else 1) + n * hw[0] * hw[1] * 8

    @property
    def host_images(self) -> bool:
        """The lean forward takes its images on the host, by chunks (`Trunk`)."""
        return "lean" in self.numerics

    def _grab(self, _mod, args, out):
        self._cap = (out, args[1])

    @classmethod
    def input_hw(cls, h0: int, w0: int) -> tuple[int, int]:
        """LONG_SIDE px on the long side, the aspect kept, each side rounded to the
        patch (Pi4's `load_images` rule)."""
        s = LONG_SIDE / max(h0, w0)
        return (
            max(1, round(h0 * s / cls.patch)) * cls.patch,
            max(1, round(w0 * s / cls.patch)) * cls.patch,
        )

    def _check(self, images: torch.Tensor) -> tuple[int, int, int]:
        N, _, H, W = images.shape
        if H % self.patch or W % self.patch:
            raise ValueError(
                f"Pi4: input {H}x{W} is not a multiple of the patch {self.patch} "
                "(input_hw)"
            )
        return N, H, W

    def _tokens(self, N: int, H: int, W: int) -> TrunkTokens:
        tok, pos = self._cap
        self._cap = None
        if tuple(tok.shape[:2]) != (N, N_SPECIAL + (H // 16) * (W // 16)):
            raise RuntimeError(f"Pi4: the readout gave {tuple(tok.shape)}")
        return TrunkTokens(
            tok, N_SPECIAL, (H // self.patch, W // self.patch), self.patch, pos
        )

    @torch.inference_mode()
    def run(
        self, images: torch.Tensor, *, geometry_device: str | None = None
    ) -> tuple[TrunkTokens, InitGeometry]:
        """images [N, 3, H, W] RGB in [0, 1] at `input_hw` -> (tokens, the init
        computed on `geometry_device`, None: the images' device): one documented
        forward."""
        N, H, W = self._check(images)
        self._cap = None
        self._numerics_state.tokens_per_view = N_SPECIAL + (H // 16) * (W // 16)
        self._numerics_state.grid = (H // 16, W // 16)
        self._numerics_state.calls = 0
        if "lean" in self.numerics:  # tap and geometry on the host
            from pi4.models.layers import patch_positions

            dev = self.m.geometry_decoder.register_tokens.device
            pos = patch_positions(N, H // self.patch, W // self.patch, dev)
            tap, (cam, K, depth, conf) = _lean(
                self.m, images, self.numerics, pos, geometry_device
            )
            to = geometry_device or "cpu"
            geo = InitGeometry(*(t.float().to(to) for t in (cam, K, depth, conf)))
            grid = (H // self.patch, W // self.patch)
            tok = (tap, N_SPECIAL, grid, self.patch, pos, self.numerics)
            return TrunkTokens(*tok, self._numerics_state.sample_fraction), geo
        out = self.m(images[None])
        tokens = self._tokens(N, H, W)
        return tokens, geometry(out, geometry_device)

    @torch.inference_mode()
    def tokens(self, images: torch.Tensor) -> TrunkTokens:
        """The matcher-only forward (module docstring)."""
        from pi4.models.layers import patch_positions

        N, H, W = self._check(images)
        x = images[None].float()
        mean = x.new_tensor(MEAN).reshape(1, 1, 3, 1, 1)
        std = x.new_tensor(STD).reshape(1, 1, 3, 1, 1)
        positions = patch_positions(N, H // self.patch, W // self.patch, x.device)
        self._cap = None
        self._numerics_state.tokens_per_view = N_SPECIAL + (H // 16) * (W // 16)
        self._numerics_state.grid = (H // 16, W // 16)
        self._numerics_state.calls = 0
        with (
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            enc = self.m.encoder(((x - mean) / std).flatten(0, 1))
            self.m.geometry_decoder(enc, positions, 1, N)
        return self._tokens(N, H, W)

    def init(
        self, images: torch.Tensor, *, geometry_device: str | None = None
    ) -> InitGeometry:
        return self.run(images, geometry_device=geometry_device)[1]

    def donor_gates(self, b: int, n: int):
        """The decoder's (frame, global) time gates at DONOR_STEP for b sequences of n
        views, as the training adapter forms them (bf16 autocast)."""
        dec = self.m.geometry_decoder
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return dec.frame_gates(DONOR_STEP, b * n), dec.global_gates(DONOR_STEP, b)

    def layout(self) -> AdaptorLayout:
        """Pi4's decoder frame block and global block (built by Pi4's own Block class;
        their weights are the matcher's) looped by `Pi4LoopedAdaptor` with this trunk's
        donor gates."""
        from pi4.models.layers import Block

        upstream()

        def block():
            return Block(self.dim, 16, normalize=True, scaled=True)

        return AdaptorLayout(
            steps=(("frame", block(), True), ("global", block(), False)),
            attend=_attend,
            adaptor=functools.partial(Pi4LoopedAdaptor, donor=self.donor_gates),
        )
