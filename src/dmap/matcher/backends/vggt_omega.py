# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The VGGT-Omega trunk: ONE forward over a view set gives the matcher's tokens and the
initial geometry.

VGGT-Omega's code and weights are under the FAIR Noncommercial Research License and are
not part of dmap.matcher. The upstream package is installed beside it, pinned by commit
(`--no-deps`: upstream pins numpy<2, and at run time it needs only torch and numpy):

    pip install --no-deps "git+https://github.com/facebookresearch/vggt-omega@39a0cb8af88554f15ddcb5354cd52bde588fa014"

and imported only inside this module's functions, after its source files are checked
against `SOURCES` (another commit is refused by name). This module is ours: it builds
the model, taps the token stream and decodes the geometry.

The tokens are the stream ENTERING frame block 17 (a pre-hook), i.e. the output of block
16, not upstream's cached output of layer 17. `g2f`: the first g2f global inter-frame
blocks run as per-frame attention (a training-free switch the video rows use); it is
applied by an override bound on this model's aggregator, the same ops in the same order
as a patched `_run_inter_frame_attention_block`, so upstream stays unpatched.
`numerics`: the trunk numerics switches of numerics.py (off by default, each
changes the output), bound on this model's modules the same way; `sample_fraction`: the
sampled attention's budget (numerics.check_fraction).
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from dmap.pipeline.frontend import AdaptorLayout, InitGeometry, TrunkTokens

from ..weights import check_file, load_to_device
from . import UpstreamMissing
from . import numerics as trunk_numerics

COMMIT = "39a0cb8af88554f15ddcb5354cd52bde588fa014"
INSTALL = (
    "pip install --no-deps "
    f'"git+https://github.com/facebookresearch/vggt-omega@{COMMIT}"'
)
#: sha256 of every upstream file this backend imports, at COMMIT
SOURCES = {
    "__init__.py": "0447a62b3f2ba22950c0a1eaa8f222af49bb9eff6b6f7c6bd85d90c804369083",
    "models/__init__.py": (
        "03f463ab5ff4d343e0ef74431f21b6d049a464aaeba98ccfb23fad0bbd6ecac8"
    ),
    "models/aggregator.py": (
        "6b78e36ce52873edce789c97cd37dd0092b1fd5186c8e81bc650cf9c6af0fa3e"
    ),
    "models/vggt_omega.py": (
        "0432482a3144453b954cf6f3e11a6e198d2fac5c19bcb32fa1252a589ec82fd6"
    ),
    "models/heads/__init__.py": (
        "8ad0eab0cbd8b0d0b96fac525bba3ce401bab7b5da83005cf7c7ad17c39adb77"
    ),
    "models/heads/camera_head.py": (
        "ff12f931f12df8cd2a65e58f13c2fed01e648747c9e06b0b966df283b600fd47"
    ),
    "models/heads/dense_head.py": (
        "40261c8ae7f12aca04f1ae0ff1dc6e2ae10d09daf2c6ecd781bbd3e2aad123d8"
    ),
    "models/heads/text_alignment_head.py": (
        "e683011ca06ddf952dd2ae55f00ade500ffdd85070acf20c6d381599348e41d7"
    ),
    "models/heads/utils.py": (
        "72b6c9edd0d0db49e780dd89e05c0f8c3e917df22b7ba373c3a1025fd598c468"
    ),
    "models/layers/__init__.py": (
        "4eb3279d6ce40d641b7b6dcd6d761848a79386761c6cea19481a57e43fe7bbd5"
    ),
    "models/layers/attention.py": (
        "44a73b818abf6634c87a20a720c15255808f1cc0de9b61c0a866fa8dff305c86"
    ),
    "models/layers/block.py": (
        "6a24df9816017cd2c50ce2d0f94c50cf46c9e75f241401dbdcb705c8839f2c2f"
    ),
    "models/layers/ffn_layers.py": (
        "f1ac17ac2c335edfb9c423a3b5e935ff0e11a635c17d031effa229eba98dba7d"
    ),
    "models/layers/layer_scale.py": (
        "4817e001e32bc566a74ba9c17677e3c994a7802135dff42777a4fa95fa4f3b01"
    ),
    "models/layers/patch_embed.py": (
        "d2b8778793de1b2f31739263cd06e02214067bdde990da77d887b97a0d9c7be3"
    ),
    "models/layers/rms_norm.py": (
        "474a2f31700d8cbb6f7ba72ff696adc03b2b308dc4b715052c22c86c4e3d5b56"
    ),
    "models/layers/rope_position_encoding.py": (
        "75447ac59848596f0353009ce16fe024d911914debd81e23abd2255636ecc5a1"
    ),
    "models/layers/utils.py": (
        "0629d985c307a4df8bcab08e48ccac7f5e7f3de06674d915d798bbf476b930e4"
    ),
    "models/layers/vision_transformer.py": (
        "7464c73e1f229c3fe230764887353d1072c0c8e1a61867856fffd24774b8afb6"
    ),
    "utils/__init__.py": (
        "58cc00a3bfd523e6b0d396a37defe8748f8e9b402db7c416e6492d3c6e37e56a"
    ),
    "utils/pose_enc.py": (
        "494b1b2482c748bc07499f5e695e0d36fd36dda4380d5a112b5e1b0937d31359"
    ),
    "utils/rotation.py": (
        "4f05fdf1f26c0dbcf6eb3246dc0dec0e050dd72003c964f44026d57e0b446669"
    ),
}
# the matcher reads the stream entering block 17 (= the output of block 16)
TAP_BLOCK = 16
TOKEN_BUDGET = 1024  # patch tokens per view of the balanced input
LEAN_VIEWS = 16  # views a chunk of the lean forward's frame-wise steps
LEAN_TOKENS = 1 << 16  # tokens a chunk of the lean forward's per-token steps
DENSE_VIEWS = 8  # views a dense head call (upstream DenseHead's frames_chunk_size)


def check_sources(
    package: str, label: str, sources: dict[str, str], commit: str, install: str
) -> Path:
    """The root of the installed upstream `package` (the `label` backend's), each file
    of `sources` (path -> sha256 at `commit`) checked before anything of it is
    imported: `UpstreamMissing` with the install line names a missing package or the
    files that differ. The manifest check of every backend on a pinned package."""
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise UpstreamMissing(
            f"the {label} backend needs the upstream package {package}: {install}"
        )
    root = Path(spec.submodule_search_locations[0])
    bad = [
        f
        for f, h in sources.items()
        if not (root / f).is_file()
        or hashlib.sha256((root / f).read_bytes()).hexdigest() != h
    ]
    if bad:
        raise UpstreamMissing(
            f"{package} at {root} is not commit {commit[:7]} (these files differ: "
            f"{bad}): {install}"
        )
    return root


def balanced_hw(h0: int, w0: int, budget: int, patch: int) -> tuple[int, int]:
    """VGGT-Omega's `balanced` rule: the aspect-preserving input of an h0 x w0 image
    with about `budget` patch tokens of `patch` pixels."""
    ar = h0 / w0
    wp = max(4, round(math.sqrt(budget / ar)))
    hp = max(4, round(budget / wp))
    return hp * patch, wp * patch


def block_layout(block_cls, mlp_cls) -> AdaptorLayout:
    """The frame block and the global block, each built as VGGT-Omega's Aggregator
    builds its blocks, from the caller's verified upstream classes (`block_cls`: its
    SelfAttentionBlock, `mlp_cls`: its Mlp); the frame step takes the RoPE tables, the
    global step none. Their weights are the matcher's, not the trunk's."""

    def block():
        return block_cls(
            dim=1024,
            num_heads=16,
            ffn_ratio=4.0,
            qkv_bias=True,
            proj_bias=True,
            ffn_bias=True,
            ffn_layer=mlp_cls,
            init_values=1e-5,
            use_qk_norm=True,
            mask_k_bias=True,
        )

    return AdaptorLayout(
        steps=(("frame", block(), True), ("global", block(), False)), attend=_attend
    )


@functools.cache
def upstream():
    """The pinned upstream package `vggt_omega`, its sources checked against SOURCES
    first."""
    check_sources("vggt_omega", "VGGT-Omega", SOURCES, COMMIT, INSTALL)
    import vggt_omega

    return vggt_omega


def _attend(block, x, pos):
    return block.attn(x, rope=pos)


def _frame_attention_first(agg, g2f: int) -> None:
    """Bind on `agg` an inter-frame block that runs its first `g2f` global blocks per
    frame (module docstring)."""
    original = agg._run_inter_frame_attention_block

    def run(
        tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx, attention_type
    ):
        if attention_type == "global" and block_idx < g2f:
            tokens = tokens.view(batch_size, num_frames, num_tokens, embed_dim)
            tokens = agg.inter_frame_blocks[block_idx](
                tokens.reshape(batch_size * num_frames, num_tokens, embed_dim), None
            )
            return tokens.view(batch_size, num_frames, num_tokens, embed_dim)
        return original(
            tokens,
            batch_size,
            num_frames,
            num_tokens,
            embed_dim,
            block_idx,
            attention_type,
        )

    agg._run_inter_frame_attention_block = run


def _dense_in(dh, i: int, frame, x, a: int, b: int, S: int, grid) -> torch.Tensor:
    """DenseHead._forward_impl's input `i` of views a:b up to its projection: the norm
    and projection of the cached layer's patch tokens [frame block's, global block's]
    (`frame` on the host, `x` the stream), by upstream's ops in its order."""
    dev = dh.norm.weight.device
    t = dh.norm(torch.cat([frame[a:b].to(dev), x[a:b, S:].to(dev)], dim=-1))
    return dh.projects[i](t.permute(0, 2, 1).reshape((b - a, t.shape[-1], *grid)))


def _lean_dense(dh, feats: dict, frame, x, S: int, hw, grid):
    """DenseHead.forward over chunks of DENSE_VIEWS views (upstream's frames_chunk_size)
    from the projected cached layers `feats` (host, a list a layer) and the last layer
    (frame on the host, x) -> depth and depth_conf [N, H, W] on the host."""
    H, W = hw
    depth, conf, last = [], [], dh.intermediate_layer_idx[-1]
    for a in range(0, x.shape[0], DENSE_VIEWS):
        b = min(x.shape[0], a + DENSE_VIEWS)
        ms = []
        for i, layer in enumerate(dh.intermediate_layer_idx):
            if layer == last:
                y = _dense_in(dh, i, frame, x, a, b, S, grid)
            else:
                y = feats[layer][a // DENSE_VIEWS].to(dh.norm.weight.device)
            ms.append(dh.resize_layers[i](dh._apply_pos_embed(y, W, H)))
        f = dh._apply_pos_embed(dh.scratch_forward(ms), W, H)
        d = F.pixel_shuffle(dh.proj(f), dh.final_shuffle_factor).permute(0, 2, 3, 1)
        depth.append(torch.exp(d)[..., 0].cpu())
        if hasattr(dh, "proj_conf"):
            c = F.pixel_shuffle(dh.proj_conf(f), dh.final_shuffle_factor)
            conf.append((1.0 + torch.exp(c.permute(0, 2, 3, 1).squeeze(-1))).cpu())
    return torch.cat(depth), torch.cat(conf) if conf else None


def lean_blocks(m, x, views, rope, hw, grid, out, tap_block, g2f=0):
    """Run one aggregator pass in place. With out=None only the updated stream
    survives. Otherwise save the matcher tap and depth and return camera tokens."""
    agg, dh = m.aggregator, m.dense_head
    dev = dh.norm.weight.device
    S = int(agg.patch_token_start)
    feats, frame = {}, None
    N, T, C = x.shape
    for i in range(agg.depth):
        if out is not None and i == tap_block + 1:
            out["tap"] = x.to("cpu", copy=True)
        for a, b in views:
            trunk_numerics.frame_step(agg.frame_blocks[i], x, a, b, rope)
        if out is not None and i == agg.depth - 1:
            frame_special = x[:, :S].clone()
        cached = out is not None and i in dh.intermediate_layer_idx
        if cached:
            frame = x[:, S:].to("cpu", copy=True)
        kind = agg.inter_frame_attention_types[i]
        blk = agg.inter_frame_blocks[i]
        if kind == "global" and i < g2f:
            for a, b in views:
                x[a:b] = blk(x[a:b].to(dev), None)
        elif kind == "global":
            trunk_numerics.lean_global(blk, x.view(N * T, C), LEAN_TOKENS)
        elif kind == "register":
            x[:, :S] = blk(x[:, :S].reshape(1, N * S, C).to(dev), None).view(N, S, C)
        else:
            raise ValueError(f"lean: inter-frame attention type {kind!r}")
        if cached and i != dh.intermediate_layer_idx[-1]:
            with torch.autocast(device_type="cuda", enabled=False):
                j = dh.intermediate_layer_idx.index(i)
                feats[i] = [
                    _dense_in(
                        dh, j, frame, x, a, min(N, a + DENSE_VIEWS), S, grid
                    ).cpu()
                    for a in range(0, N, DENSE_VIEWS)
                ]
            frame = None  # release before the next cached layer allocates its copy
    if out is None:
        return None
    if dh.intermediate_layer_idx[-1] != agg.depth - 1:
        raise ValueError("lean: the dense head's last layer is not the last")
    with torch.autocast(device_type="cuda", enabled=False):
        out["depth"], out["depth_conf"] = _lean_dense(dh, feats, frame, x, S, hw, grid)
    return torch.cat([frame_special, x[:, :S]], dim=-1)[None].to(dev)


def _lean_pose_enc(
    m, images: torch.Tensor, g2f: int, out: dict, host: bool = False
) -> torch.Tensor:
    """VGGT-Omega's pose encoding [1, N, 9] of images [N, 3, H, W] (RGB in [0, 1], or
    uint8; on any device, moved by chunks) by the lean forward (numerics.py "lean"):
    upstream's Aggregator.forward and camera head, block for block. `out` also
    takes, on the host: "tap", the matcher's tap [N, T, C] (the input of frame block
    TAP_BLOCK + 1), and "depth" and "depth_conf" [N, H, W]: each cached layer's
    frame-block patch tokens wait on the host while its global block runs, then its
    projection (_dense_in) waits there by DENSE_VIEWS
    views, the last layer's taken at the end (_lean_dense). host ("offload"): the
    stream x waits in pinned host memory and passes the card by chunks."""
    agg = m.aggregator
    dev = agg.camera_token.device
    N, _, H, W = images.shape
    Hp, Wp = H // agg.patch_size, W // agg.patch_size
    grid = (Hp, Wp)
    S = int(agg.patch_token_start)
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    views = [(a, min(N, a + LEAN_VIEWS)) for a in range(0, N, LEAN_VIEWS)]
    with torch.autocast(device_type="cuda", dtype=amp):
        rs, rc = agg.rope_embed(H=Hp, W=Wp)
        rope = (rs.to(dev, torch.float32), rc.to(dev, torch.float32))
        x = None
        for a, b in views:
            im = images[a:b].to(dev, non_blocking=True)
            if im.dtype == torch.uint8:
                im = im.float() / 255
            im = ((im[None] - agg._resnet_mean) / agg._resnet_std)[0]
            pt = agg.patch_embed(im)
            if isinstance(pt, dict):
                pt = pt["x_norm_patchtokens"]
            first = [
                0 if i == 0 else 1 for i in range(a, b)
            ]  # slice_expand_and_flatten
            t = torch.cat(
                [agg.camera_token[0, first], agg.register_token[0, first], pt], dim=1
            )
            if x is None:
                x = t.new_empty(N, t.shape[1], t.shape[2])
                if host:
                    x = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
            x[a:b] = t
            del t, pt, im
        last = lean_blocks(m, x, views, rope, (H, W), grid, out, TAP_BLOCK, g2f)
        del x
    with torch.autocast(device_type="cuda", enabled=False):
        return m.camera_head([last], patch_token_start=S)


def geo_preds(raw: dict, in_hw) -> InitGeometry:
    """VGGT-Omega's outputs -> geometry at the input size, on their device."""
    from vggt_omega.utils.pose_enc import encoding_to_camera

    H, W = int(in_hw[0]), int(in_hw[1])
    # cam_from_world's [R | t] (B, V, 3, 4)
    rt, K = encoding_to_camera(raw["pose_enc"], (H, W))
    cam_from_world = torch.eye(4, device=rt.device, dtype=rt.dtype).repeat(
        1, rt.shape[1], 1, 1
    )
    cam_from_world[..., :3, :4] = rt
    d = raw["depth"][..., 0] if raw["depth"].ndim == 5 else raw["depth"]
    dc = raw["depth_conf"][..., 0] if raw["depth_conf"].ndim == 5 else raw["depth_conf"]
    if tuple(d.shape[-2:]) != (H, W) or tuple(dc.shape[-2:]) != (H, W):
        raise ValueError(
            f"geo_preds: depth {tuple(d.shape)} / conf {tuple(dc.shape)} at input "
            f"{in_hw}"
        )
    return InitGeometry(
        world_from_cam=torch.linalg.inv(cam_from_world.double()).float()[0],
        K=K[0],
        depth=d[0],
        depth_conf=dc[0],
    )


class LeanInputs:
    """Host admission for a lean aggregator and its projected dense head."""

    def host_bytes(self, n: int, hw) -> int:
        """The host bytes of the lean forward (numerics "lean") over n views
        of an hw input at their peak, for the host admission: the stream ("offload"),
        the tap, the cached layer's frame tokens, the earlier
        cached layers' projections (float32) and the depth and confidence (its view
        caches hold less: the tap, the stream, one tapped output). "offload": the
        global block's q waits there beside the stream (counted float32). 0 without
        "lean"."""
        if "lean" not in self.numerics:
            return 0
        P = (hw[0] // self.patch) * (hw[1] // self.patch)
        s = n * (self.n_special + P) * self.dim * 4
        b = 2 * s if "offload" in self.numerics else 0
        dh = self.m.dense_head
        ch = sum(c.out_channels for c in dh.projects[: len(dh.projects) - 1])
        return b + s + n * P * (self.dim + ch) * 4 + n * hw[0] * hw[1] * 8

    @property
    def host_images(self) -> bool:
        """The lean forward takes its images on the host, by chunks (`Trunk`)."""
        return "lean" in self.numerics


class VGGTOmega(LeanInputs, torch.nn.Module):
    """The VGGT-Omega 1B trunk (`vggt_omega_1b_512.pt`) on `device`; a `SharedForward`
    (module docstring)."""

    name = "vggt_omega"
    TRUNK_FILE = "vggt_omega_1b_512.pt"
    MATCHER_FILE = "dmap_vggt_omega.pt"
    # takes `g2f`: its first g2f global blocks can run as per-frame attention
    frame_attention_switch = True
    patch = 16
    dim = 1024
    upstream = staticmethod(upstream)

    def __init__(
        self,
        weights: str | Path,
        *,
        device: str = "cuda",
        g2f: int = 0,
        verify: bool = False,
        numerics=(),
        sample_fraction=None,
    ):
        super().__init__()
        fraction = trunk_numerics.check_fraction(sample_fraction, numerics)
        vo = upstream()
        check_file(weights, sha256=verify)
        # built on the meta device and given the checkpoint's own (mmap'ed) tensors: no
        # random init of 1B parameters and no 4.6 GB read-then-copy
        with torch.device("meta"):
            m = vo.VGGTOmega(enable_depth=True)
        load_to_device(m, torch.load(weights, map_location="cpu", mmap=True), device)
        meta = [n for n, t in [*m.named_parameters(), *m.named_buffers()] if t.is_meta]
        if meta:
            raise ValueError(
                f"{weights}: VGGT-Omega tensors not in the checkpoint: {meta[:5]}"
            )
        if int(m.aggregator.patch_size) != self.patch:
            raise ValueError(
                f"{weights}: patch {m.aggregator.patch_size}, this backend reads patch "
                f"{self.patch}"
            )
        self.g2f = int(g2f)
        if g2f:
            _frame_attention_first(m.aggregator, int(g2f))
        # the trunk numerics switches (numerics.py), all off by default
        self.numerics = trunk_numerics.check(numerics)
        self._numerics_state = trunk_numerics.State()
        self._numerics_state.sample_fraction = fraction
        self.numerics_applied = (
            trunk_numerics.apply_vggt_omega(
                m.aggregator, self.numerics, self._numerics_state
            )
            if self.numerics
            else {}
        )
        self._tap = None
        m.aggregator.frame_blocks[TAP_BLOCK + 1].register_forward_pre_hook(self._grab)
        self.m = m.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.n_special = int(m.aggregator.patch_token_start)

    def _grab(self, _mod, args):
        self._tap = args[0]

    @classmethod
    def input_hw(cls, h0: int, w0: int) -> tuple[int, int]:
        """The aspect-preserving input with ~TOKEN_BUDGET patch tokens (VGGT-Omega's
        `balanced` rule)."""
        return balanced_hw(h0, w0, TOKEN_BUDGET, cls.patch)

    @staticmethod
    def layout() -> AdaptorLayout:
        """`block_layout` of VGGT-Omega's own block classes."""
        upstream()
        from vggt_omega.models.layers import Mlp, SelfAttentionBlock

        return block_layout(SelfAttentionBlock, Mlp)

    @torch.inference_mode()
    def run(
        self, images: torch.Tensor, *, geometry_device: str | None = None
    ) -> tuple[TrunkTokens, InitGeometry]:
        """images [N, 3, H, W] RGB in [0, 1], H and W multiples of 16 -> (tokens,
        geometry computed on `geometry_device`, None: the images' device)."""
        N, _, H, W = images.shape
        if H % self.patch or W % self.patch:
            raise ValueError(
                f"VGGTOmega.run: input {H}x{W} is not a multiple of the patch "
                f"{self.patch} (input_hw)"
            )
        Hp, Wp = H // self.patch, W // self.patch
        self._tap = None
        self._numerics_state.tokens_per_view = self.n_special + Hp * Wp
        self._numerics_state.grid = (Hp, Wp)
        rs, rc = self.m.aggregator.rope_embed(H=Hp, W=Wp)
        pos = (
            rs.to(device=images.device, dtype=torch.float32),
            rc.to(device=images.device, dtype=torch.float32),
        )
        if "lean" in self.numerics:
            # the lean forward: tap and geometry on the host (or geometry_device)
            out = {}
            enc = _lean_pose_enc(
                self.m, images, self.g2f, out, "offload" in self.numerics
            )
            self._tap = None
            raw = {"pose_enc": enc, "depth": out["depth"][None]}
            raw["depth_conf"] = out["depth_conf"][None]
            if geometry_device is not None:  # computed there, as the stock forward
                raw = {k: v.to(geometry_device) for k, v in raw.items()}
            g = geo_preds(raw, (H, W))
            to = geometry_device or "cpu"
            g = InitGeometry(
                *(t.to(to) for t in (g.world_from_cam, g.K, g.depth)),
                g.depth_conf.to(to),
            )
            tok = (out["tap"], self.n_special, (Hp, Wp), self.patch, pos, self.numerics)
            return TrunkTokens(*tok, self._numerics_state.sample_fraction), g
        raw = self.m(images[None])
        tokens = self._tap.reshape(N, -1, self._tap.shape[-1])
        self._tap = None
        if geometry_device is not None:
            raw = {
                k: raw[k].to(geometry_device)
                for k in ("pose_enc", "depth", "depth_conf")
            }
        return TrunkTokens(
            tokens, self.n_special, (Hp, Wp), self.patch, pos
        ), geo_preds(raw, (H, W))

    def tokens(self, images: torch.Tensor) -> TrunkTokens:
        return self.run(images)[0]

    def init(
        self, images: torch.Tensor, *, geometry_device: str | None = None
    ) -> InitGeometry:
        return self.run(images, geometry_device=geometry_device)[1]
