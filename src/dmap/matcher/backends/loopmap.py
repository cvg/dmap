# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The LoopMap trunk (optional): ONE forward of LoopMap's loop over photos or video
gives the matcher's tokens and the initial geometry.

LoopMap's code and weights are under the FAIR Noncommercial Research License and are not
part of dmap.matcher. The upstream package `loopmap` is installed beside it, pinned by commit
(`--no-deps`: at run time it needs only torch, numpy, safetensors and Triton, which dmap
already requires):

    pip install --no-deps "git+https://github.com/facebookresearch/loopmap@7f1723b2d8b5a0f3895d989c10513406e456e738"

and imported only inside this module's functions, after its source files are checked
against `SOURCES` (another commit is refused by name). Its weights are
`model.safetensors` of Hugging Face facebook/loopmap, kept in a weights folder as
`loopmap.safetensors` (`python -m dmap.matcher.weights fetch loopmap --dest DIR`). The
matcher trained on its tokens, `dmap_loopmap.pt`, is a derivative of those
weights under the same licence (THIRD_PARTY.md says where it comes from).

This module is ours. It builds the model with upstream's `LoopMap.from_checkpoint`,
runs upstream's loop for exactly `PASSES` passes (`LoopMap.forward` with a stopping
cutoff of 0, which decodes the last pass), taps the stream entering frame block 17 of
the last pass (a pre-hook: the tap the matcher was trained on, at K = 4) and turns the
pose encoding into cameras with upstream's `encoding_to_camera`.

- Input: `LONG_SIDE` = 512 px on the long side, preserving aspect ratio up to patch
  rounding (half-up to a multiple of 16, matching LoopMap's own `inference_size_hw`):
  336 x 512 for 3:2, 384 x 512 for 4:3, 288 x 512 for 16:9. The refiner canvas stays
  VGGT-Omega's (`canvas_trunk`): 416 x 624 for a 3:2 photo.
- Depth confidence: LoopMap predicts none (upstream drops the untrained confidence head
  of its checkpoint), so `depth_conf` is 1 everywhere: the depth prior weighs every cell
  alike.
- Upstream's fused Triton kernels (`loopmap.models.accelerated.fused_ops`) run the image
  encoder, the frame blocks and the per-token steps of the global blocks wherever this
  GPU supports them (`fused`, None: ask upstream). They are called from the installed
  package. Its int8 trunk weights are not used: they cost accuracy on some scenes.
- The block walk is VGGT-Omega's. It keeps the original tokens on the host until the
  last fusion and decodes only the last pass.
  ASAP-3R uses a seed per global block, reused each pass. The keys themselves
  depend on the current pass through the queries and keys.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import torch

from dmap.pipeline.frontend import AdaptorLayout, InitGeometry, TrunkTokens

from ..weights import check_file
from . import numerics as trunk_numerics
from . import vggt_omega
from .vggt_omega import (
    LEAN_VIEWS,
    LeanInputs,
    block_layout,
    check_sources,
    lean_blocks,
)

COMMIT = "7f1723b2d8b5a0f3895d989c10513406e456e738"
INSTALL = (
    f'pip install --no-deps "git+https://github.com/facebookresearch/loopmap@{COMMIT}"'
)
#: sha256 of every upstream file this backend imports, at COMMIT
SOURCES = {
    "__init__.py": "69fa4ac30ad401b4a0408a7cc7cfa4e1c8334dc9c2d709a9079c9359d2bd7051",
    "_version.py": "aacabac20d76940af31f8fbb07044403dad89e46d970c33693c0671713fdf648",
    "inference.py": "925d6336aaf61b6bad93f71d02e0d066e311307aac0b413d3cd1e8390348506b",
    "models/__init__.py": (
        "fcd0c844e37e18dae2be933ed6afb515444f0f6597263fa72b0fa577b2036a56"
    ),
    "models/_device.py": (
        "a17d58fc5e3c191de65fe63ff258b33499e1a68ee9a5703e0fc7cabb7139319d"
    ),
    "models/accelerated/__init__.py": (
        "b05aa745dbaefd8181e438c4004097b45adb5481282aff0cb1bfdd246aa565dc"
    ),
    "models/accelerated/config.py": (
        "06d07add95c606f8c38ddc76fdcf09a3c311bfc9f66c125982c7ad0ea28c0cfa"
    ),
    "models/accelerated/fused_ops.py": (
        "0f280c72e749f3d3c1e693013621b235a6254b1d36b93591c1d38885017cd049"
    ),
    "models/accelerated/schedule.py": (
        "2a57fca17ab8da2dcbb869b8e84c0444814699b0824d4d04c562bef22b87c775"
    ),
    "models/adaptive_stopping.py": (
        "f276576b592ed00f17a17008f63416749d9be03fe8a24dc3e9563c1f8a732ddb"
    ),
    "models/heads/__init__.py": (
        "195c588a4ec597d126944d06ac11aecb827c7cd74eb401cb10971973b6abbb3c"
    ),
    "models/heads/camera_head.py": (
        "3ad8f763a266ef532f4799a8465a8fdca30f7f6942f71b697228bba9ed61d79e"
    ),
    "models/heads/dense_head.py": (
        "1ba52eedad1d496daf967aa3e3c550c5070cce575a56d02ad81f4f2778a5240a"
    ),
    "models/heads/utils.py": (
        "7c69e81dc25413f632fd2285aec162b6f8594c17419497730506e9dcc1ceb07e"
    ),
    "models/layers/__init__.py": (
        "023e61dfad9c253c5dbdaa754073c870946dc0ae0cdc8f0845cf9fb4e3527b6b"
    ),
    "models/layers/aggregator.py": (
        "616514053817422ea13b5065b11dd3776bcef0998b35610e17353fb35ad3315a"
    ),
    "models/layers/attention.py": (
        "75163c8c23f8a010da3bb23516a3bab0a793d3278836acdd4991e06c0b63ede7"
    ),
    "models/layers/block.py": (
        "2fc6a2029d78fabf6ada29640d0ba46a7efaf6cb3ce9608be700177d42a6142b"
    ),
    "models/layers/ffn_layers.py": (
        "d2f00c9696b1e1b81fd3ace6e9b8cb001edbaabbc96f1aab2a9706a1a0a0fabc"
    ),
    "models/layers/image_encoder.py": (
        "f4dff7d9e27435464be607093ff6a365f841f5a1fcadb94186ab7b7aa8c05c11"
    ),
    "models/layers/layer_scale.py": (
        "e2e91712a753c62c21ccd4dee7c65e8ce838ef7a5c01e73b7f89f9091d63f62c"
    ),
    "models/layers/patch_embed.py": (
        "6a970dab0f0086cc73535678d8725ee0101c950278a3ae81528bb8f2e0d1e8fa"
    ),
    "models/layers/rms_norm.py": (
        "a9f2abda4557ebf48ba20e3cfc4208f5f2280da41e2bcf7927f630776d9a1b07"
    ),
    "models/layers/rope_position_encoding.py": (
        "b9e2be4907e27a466c92e8075a6bd0eb5815674c8ca68c8b52482a5dc9364581"
    ),
    "models/layers/utils.py": (
        "eedc5a296c5e7dcff6c3f0c906c6eca3e6475a091d034ebf1bcac707d46f7c9f"
    ),
    "models/layers/vision_transformer.py": (
        "ba4c48d653414600ebb86eb0ce0855ba7d89b98b595b202bbcec8284f95a5073"
    ),
    "models/loopmap.py": (
        "882f48f307df4c2cf8ff9804c7509b27806916d9d24c9cb10a051215c948e10b"
    ),
    "models/memory_efficient_inference.py": (
        "741d0be5497d9dc31da96d38e523d9b33b36047d39ceb811fdff53816906f0e4"
    ),
    "models/sequence_parallel_inference.py": (
        "623d142565d5907f98ea5eccc2bafb171d9a88ba51454dd675650804c1374698"
    ),
    "models/weight_quantization.py": (
        "bf0a16b2cfcc511e6b0d42db209bcfc13fae7289c4329faa361382678a207ec9"
    ),
    "sequence_parallel.py": (
        "316cd2d7913eed122937a28cb3cddc68a4a9c651a8613c26c31837d363349cea"
    ),
    "utils/__init__.py": (
        "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062"
    ),
    "utils/camera.py": (
        "5efcd847b63f1ff313e28d48621df1d2d1284f2380cd95a821047ebccca83838"
    ),
}
#: the passes of LoopMap's loop: the matcher was trained on the tap of the fourth
PASSES = 4
# the matcher reads the stream entering block 17 (= the output of block 16)
TAP_BLOCK = 16
LONG_SIDE = 512  # px on the long side (LoopMap's native inference_size_hw rule)


@functools.cache
def upstream():
    """The pinned upstream package `loopmap`, its sources checked against SOURCES
    first."""
    check_sources("loopmap", "LoopMap", SOURCES, COMMIT, INSTALL)
    import loopmap
    import loopmap.utils.camera  # the pose decode

    return loopmap


def geo_preds(pose_enc: torch.Tensor, depth: torch.Tensor, in_hw) -> InitGeometry:
    """LoopMap's last-pass pose encoding [1, V, 9] and depth [1, V, H, W] -> geometry at
    the input size, on their device; the depth confidence 1 (module docstring)."""
    encoding_to_camera = upstream().utils.camera.encoding_to_camera
    H, W = int(in_hw[0]), int(in_hw[1])
    # cam_from_world's [R | t] (1, V, 3, 4)
    rt, K = encoding_to_camera(pose_enc, (H, W))
    cam_from_world = torch.eye(4, device=rt.device, dtype=rt.dtype).repeat(
        1, rt.shape[1], 1, 1
    )
    cam_from_world[..., :3, :4] = rt
    if depth.ndim != 4 or tuple(depth.shape[-2:]) != (H, W):
        raise ValueError(f"geo_preds: depth {tuple(depth.shape)} at input {in_hw}")
    return InitGeometry(
        world_from_cam=torch.linalg.inv(cam_from_world.double()).float()[0],
        K=K[0],
        depth=depth[0],
        depth_conf=torch.ones_like(depth[0]),
    )


def fused_usable(m) -> bool:
    """Whether upstream's fused kernels run the model `m` where it is: a CUDA card with
    bfloat16, a Triton that compiles there and the block sizes they are written for."""
    from loopmap.models.accelerated import config

    dev = m.camera_token.device
    return (
        config.cuda_supports_native_bf16(dev)
        and config.triton_is_usable(dev)
        and config.model_supports_accelerated_kernels(m, dev)
        and config.encoder_supports_fused_kernels(m.image_encoder)
    )


def _fuse(m):
    """Mark the aggregator's blocks for the fused kernels, with bfloat16 copies of their
    weights beside them -> upstream's kernel module."""
    from loopmap.models.accelerated import fused_ops

    agg = m.aggregator
    for i, kind in enumerate(agg.inter_frame_attention_types):
        agg.frame_blocks[i].trunk_fused = fused_ops
        if kind == "global":
            agg.inter_frame_blocks[i].trunk_fused = fused_ops
    fused_ops.ensure_bf16_linear_cache(agg, enabled=True)
    return fused_ops


class LoopMap(LeanInputs, torch.nn.Module):
    """The LoopMap trunk (`loopmap.safetensors`) on `device`, its loop run for PASSES
    passes; a `SharedForward` over photos or one video sequence."""

    name = "loopmap"
    TRUNK_FILE = "loopmap.safetensors"
    MATCHER_FILE = "dmap_loopmap.pt"
    # the refiner canvas and the match store of VGGT-Omega's token grid
    canvas_trunk = "dmap.matcher.backends.vggt_omega:VGGTOmega"
    video = True
    single_forward = True
    patch = 16
    dim = 1024
    upstream = staticmethod(upstream)

    def __init__(
        self,
        weights: str | Path,
        *,
        device: str = "cuda",
        verify: bool = False,
        numerics=(),
        sample_fraction: float | None = None,
        fused: bool | None = None,
    ):
        super().__init__()
        self.numerics = trunk_numerics.check(numerics)
        self._state = trunk_numerics.State()
        self._state.sample_fraction = trunk_numerics.check_fraction(
            sample_fraction, self.numerics
        )
        lm = upstream()
        check_file(weights, sha256=verify)
        m = lm.LoopMap.from_checkpoint(weights, device=device)
        if int(m.patch_size) != self.patch or int(m.embed_dim) != self.dim:
            raise ValueError(
                f"{weights}: patch {m.patch_size} x width {m.embed_dim}, this backend "
                f"reads patch {self.patch} x width {self.dim}"
            )
        self._tap, self._taps = None, 0
        usable = fused is not False and fused_usable(m)
        if fused and not usable:
            raise ValueError(f"LoopMap's fused kernels do not run on {device}")
        self.fused = _fuse(m) if usable else None
        if not (self.host_images or self.fused):
            m.aggregator.frame_blocks[TAP_BLOCK + 1].register_forward_pre_hook(
                self._grab
            )
        self.numerics_applied = trunk_numerics.apply_vggt_omega(
            m.aggregator, self.numerics, self._state
        )
        self.m = m.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.n_special = int(m.patch_token_start)
        # cutoff 0 never fires: exactly PASSES passes, the last one decoded
        self._stopping = lm.AdaptiveStoppingConfig(cutoff=0.0, max_steps=PASSES)

    def _grab(self, _mod, args):
        self._tap, self._taps = args[0], self._taps + 1

    @classmethod
    def input_hw(cls, h0: int, w0: int) -> tuple[int, int]:
        """LONG_SIDE px on the long side, preserving aspect ratio with round-half-up
        to a multiple of `cls.patch` (LoopMap's `inference_size_hw` rule)."""
        if h0 <= 0 or w0 <= 0:
            raise ValueError(f"LoopMap.input_hw: non-positive size {(h0, w0)}")
        s = LONG_SIDE / max(h0, w0)
        return (
            max(1, math.floor(h0 * s / cls.patch + 0.5)) * cls.patch,
            max(1, math.floor(w0 * s / cls.patch + 0.5)) * cls.patch,
        )

    @staticmethod
    def layout() -> AdaptorLayout:
        """`block_layout` (VGGT-Omega's frame and global blocks) of LoopMap's own block
        classes: its Aggregator builds its blocks alike."""
        upstream()
        from loopmap.models.layers import Mlp, SelfAttentionBlock

        return block_layout(SelfAttentionBlock, Mlp)

    def _lean(self, images, grid, geometry_device):
        """Encode once. Each pass after the first fuses the original tokens with
        the preceding pass's final inter-frame stream, in float32 by view slices."""
        m = self.m
        dev = m.camera_token.device
        n, _, h, w = images.shape
        shape = (n, self._state.tokens_per_view, self.dim)
        # Splitting DINOv3 and frame GEMMs changes bfloat16 rounding. Preserve
        # upstream's batch for dense scenes within a single global token chunk.
        length = n * shape[1]
        encode = n if length <= trunk_numerics.DENSE_TOKENS else LEAN_VIEWS
        batch = encode if length <= vggt_omega.LEAN_TOKENS else LEAN_VIEWS
        views = [(a, min(n, a + batch)) for a in range(0, n, batch)]
        original = torch.empty(shape, device="cpu", dtype=torch.float32)
        host = "offload" in self.numerics
        x = torch.empty_like(original, device="cpu" if host else dev, pin_memory=host)
        for a in range(0, n, encode):
            b = min(n, a + encode)
            im = images[a:b].to(dev)
            if im.dtype == torch.uint8:
                im = im.float() / 255
            special = m.special_tokens(1, b - a, has_first_view=a == 0)
            if self.fused:
                patches = self.fused.encode_vit_images_fused(m.image_encoder, im[None])
            else:
                patches = m.image_encoder(im[None])
            encoded = torch.cat((special, patches), dim=1)
            original[a:b] = encoded
            x[a:b] = encoded
            del encoded, im, patches, special
        rope = m.aggregator.patch_rope(grid, dev)
        out = {}
        for step in range(PASSES):
            final = step == PASSES - 1
            if step:
                with torch.autocast(dev.type, enabled=False):
                    for a, b in views:
                        x[a:b] = m._fuse_tokens(original[a:b].to(dev), x[a:b].to(dev))
            if final:
                del original
            with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                last = lean_blocks(
                    m, x, views, rope, (h, w), grid, out if final else None, TAP_BLOCK
                )
        del x
        with torch.autocast(dev.type, enabled=False):
            enc = m.camera_head([last], patch_token_start=self.n_special)
        home = "cpu" if self.host_images else dev
        to = geometry_device or home
        geo = geo_preds(enc.to(to), out["depth"][None].to(to), (h, w))
        return TrunkTokens(
            out["tap"].to(home),
            self.n_special,
            grid,
            self.patch,
            rope,
            self.numerics,
            self._state.sample_fraction,
        ), geo

    @torch.inference_mode()
    def run(
        self, images: torch.Tensor, *, geometry_device: str | None = None
    ) -> tuple[TrunkTokens, InitGeometry]:
        """images [N, 3, H, W] RGB in [0, 1], H and W multiples of 16 -> (tokens of the
        last pass, its geometry computed on `geometry_device`, None: the images'
        device)."""
        N, _, H, W = images.shape
        if H % self.patch or W % self.patch:
            raise ValueError(
                f"LoopMap.run: input {H}x{W} is not a multiple of the patch "
                f"{self.patch} (input_hw)"
            )
        Hp, Wp = H // self.patch, W // self.patch
        self._tap, self._taps = None, 0
        self._state.tokens_per_view = self.n_special + Hp * Wp
        self._state.grid = (Hp, Wp)
        if self.host_images or self.fused:
            return self._lean(images, (Hp, Wp), geometry_device)
        out = self.m(images[None], stopping=self._stopping)
        if self._taps != PASSES or out.executed_steps != PASSES:
            raise RuntimeError(
                f"LoopMap.run: {out.executed_steps} passes ({self._taps} taps), want "
                f"{PASSES}"
            )
        tokens = self._tap.reshape(N, -1, self._tap.shape[-1])
        self._tap = None
        pos = self.m.aggregator.patch_rope((Hp, Wp), images.device)
        pose_enc, depth = out.pose_enc, out.depth
        del out
        if geometry_device is not None:
            pose_enc, depth = pose_enc.to(geometry_device), depth.to(geometry_device)
        return TrunkTokens(
            tokens, self.n_special, (Hp, Wp), self.patch, pos
        ), geo_preds(pose_enc, depth, (H, W))

    def tokens(self, images: torch.Tensor) -> TrunkTokens:
        return self.run(images)[0]

    def init(
        self, images: torch.Tensor, *, geometry_device: str | None = None
    ) -> InitGeometry:
        return self.run(images, geometry_device=geometry_device)[1]
