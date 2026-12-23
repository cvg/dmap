# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The front end of an images-to-BA run: what the run needs from its models, as plain
tensors and small protocols.

A front end turns images into the dense BA's inputs: an initial geometry (cameras and
depth, `InitGeometry`) and, for every edge of the view graph, a dense warp with a
certainty (`Matches`). It has three parts:

- a `Trunk`: a frozen feed-forward model whose token stream at a tap (`TrunkTokens`) the
  matcher reads. When the same forward also predicts cameras and depth, the model is a
  `SharedForward`: the `Trunk` and the `Initializer` in one call. The pipeline runs a
  `SharedForward` only (`load_front_end` refuses any other trunk);
- a `Matcher`: per-view caches from the tokens, then per edge a coarse warp and a
  certainty logit;
- a `Refiner`: the coarse matches refined on a finer image canvas into the probabilities
  the BA weighs.

The models live outside dmap. This module imports no model package and no torch, and
loads no weights: a model is found by name (`resolve("package.module:attribute")`),
imported on first use, so dmap imports without any model installed. The loaders' call
shapes (`TrunkLoader`, `MatcherLoader`, `RefinerLoader`) are what the command line calls
with the weights it is given.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

__all__ = [
    "CERTAINTY_KINDS",
    "DEFAULT_MATCHER",
    "DEFAULT_REFINER",
    "DEFAULT_TRUNK",
    "INSTALL_HINT",
    "SCOPES",
    "AdaptorLayout",
    "FrontEndMissing",
    "InitGeometry",
    "Initializer",
    "Matcher",
    "MatcherLoader",
    "Matches",
    "Refiner",
    "RefinerLoader",
    "SharedForward",
    "Trunk",
    "TrunkLoader",
    "TrunkTokens",
    "resolve",
]

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

#: the front end the command line loads by default: the VGGT-Omega trunk (init and
#: tokens in one forward), the looped match decoder trained on its tokens, the
#: RoMa-Omega refiner (the `dmap.matcher` package, the `match` extra)
DEFAULT_TRUNK = "dmap.matcher.backends.vggt_omega:VGGTOmega"
DEFAULT_MATCHER = "dmap.matcher:load_matcher"
DEFAULT_REFINER = "dmap.matcher:load_refiner"
#: what `resolve` prints when the default front end's package is missing
INSTALL_HINT = {
    "dmap.matcher": (
        "pip install 'dmap[match]' (and the VGGT-Omega install line in "
        "docs/pipeline.md)"
    )
}

CERTAINTY_KINDS = ("logit", "probability")
SCOPES = ("frame", "global")


def _shape(t) -> tuple:
    return tuple(int(s) for s in t.shape)


@dataclass(frozen=True)
class TrunkTokens:
    """The token stream of one trunk forward over one view set, at the tap the matcher
    reads.

    `tokens` [N, T, C]: per view, `n_special` leading tokens (camera, registers, ...)
    then the `grid` = (Hp, Wp) patch tokens in row-major order, so T = n_special + Hp *
    Wp. `patch`: pixels per patch at the trunk input, which is therefore (Hp * patch,
    Wp * patch) pixels. `pos`: the trunk's positional encoding, opaque to everything but
    the trunk's own blocks (`AdaptorLayout.attend`). `numerics`, `sample_fraction`: the
    trunk numerics the forward ran under and its sampled attention's fraction (None:
    the default); under "lean" the tokens may be on the host, and the matcher's global
    steps take the same sampler."""

    tokens: Tensor
    n_special: int
    grid: tuple[int, int]
    patch: int
    pos: Any
    numerics: tuple = ()
    sample_fraction: float | None = None

    def __post_init__(self):
        s = _shape(self.tokens)
        hp, wp = (int(g) for g in self.grid)
        if (
            len(s) != 3
            or s[1] != self.n_special + hp * wp
            or self.n_special < 0
            or self.patch < 1
        ):
            raise ValueError(
                f"TrunkTokens: tokens {s} with n_special {self.n_special} and grid "
                f"{self.grid}: want "
                "[N, n_special + Hp * Wp, C], n_special >= 0 and patch >= 1 (patch "
                f"{self.patch})"
            )

    @property
    def n_views(self) -> int:
        """N: the views of the forward."""
        return int(self.tokens.shape[0])

    @property
    def input_hw(self) -> tuple[int, int]:
        """(H, W) of the trunk input in pixels."""
        return int(self.grid[0]) * self.patch, int(self.grid[1]) * self.patch


@dataclass(frozen=True)
class InitGeometry:
    """The initial geometry of N views at the trunk input size (H, W) (or at its init's
    own input size: `SharedForward`).

    `world_from_cam` [N, 4, 4]: the camera-to-world transform in the OpenCV camera
    convention (x right, y down, z forward); `K` [N, 3, 3]: pinhole intrinsics in pixels
    of the trunk input; `depth` [N, H, W]: z-depth along the camera's z axis;
    `depth_conf` [N, H, W]: its confidence (larger is surer)."""

    world_from_cam: Tensor
    K: Tensor
    depth: Tensor
    depth_conf: Tensor

    def __post_init__(self):
        p, k, d, c = (
            _shape(t)
            for t in (self.world_from_cam, self.K, self.depth, self.depth_conf)
        )
        n = p[0] if p else -1
        if p != (n, 4, 4) or k != (n, 3, 3) or len(d) != 3 or d[0] != n or c != d:
            raise ValueError(
                f"InitGeometry: world_from_cam {p}, K {k}, depth {d}, depth_conf {c}: "
                "want [N, 4, 4], [N, 3, 3] and two [N, H, W]"
            )

    @property
    def n_views(self) -> int:
        """N: the views."""
        return int(self.world_from_cam.shape[0])


@dataclass(frozen=True)
class Matches:
    """Dense matches of E edges (source i, target j), on a regular grid of H x W source
    cells.

    `warp` [E, H, W, 2]: where the centre of each source cell lands in the target view,
    as (x, y) normalised to [-1, 1] over the target image: the pixel coordinate is u =
    (x + 1) / 2 * width, pixel centres at c + 0.5 (the `grid_sample` convention with
    align_corners=False). `certainty` [E, H, W, 1]: a raw score when `kind` is "logit"
    (a matcher's coarse decode), a probability in [0, 1] when it is "probability" (a
    refiner's output: what the BA weighs)."""

    warp: Tensor
    certainty: Tensor
    kind: str

    def __post_init__(self):
        w, c = _shape(self.warp), _shape(self.certainty)
        if self.kind not in CERTAINTY_KINDS:
            raise ValueError(
                f"Matches: kind {self.kind!r} is not one of {CERTAINTY_KINDS}"
            )
        if len(w) != 4 or w[3] != 2 or c != w[:3] + (1,):
            raise ValueError(
                f"Matches: warp {w} / certainty {c}: want [E, H, W, 2] / [E, H, W, 1]"
            )

    @property
    def n_edges(self) -> int:
        """E: the edges."""
        return int(self.warp.shape[0])


@dataclass(frozen=True)
class AdaptorLayout:
    """The steps a match adaptor loops over a trunk's tokens, built from the trunk's own
    block class (the adaptor's weights come from the matcher's checkpoint, not from the
    trunk).

    `steps`: (scope, block, takes_pos) per step, in order. A "frame" step attends within
    each view ([N, T, C]), a "global" step across the whole view set ([1, N * T, C]);
    `takes_pos`: the step's attention gets `TrunkTokens.pos`, else None. A block exposes
    `norm1, attn, ls1, norm2, mlp, ls2` (a pre-norm transformer block with layer scale).
    `attend(block, x, pos)`: the block's attention on the normalised stream x, the one
    call that differs between trunks. `adaptor`: None (the matcher's own looped
    adaptor over these steps), or a factory `adaptor(layout, dim, k)` of the trunk's own
    loop, for a trunk whose blocks take their gains differently (Pi4's: scaled by its
    frozen decoder's time gates, the last step tapped)."""

    steps: tuple
    attend: Any
    adaptor: Any = None

    def __post_init__(self):
        bad = [
            s
            for s in self.steps
            if len(s) != 3 or s[0] not in SCOPES or not isinstance(s[2], bool)
        ]
        if not self.steps or bad:
            raise ValueError(
                f"AdaptorLayout: steps must be (scope in {SCOPES}, block, takes_pos: "
                f"bool) triples, at least one; got {bad or self.steps}"
            )
        if not callable(self.attend):
            raise TypeError(
                "AdaptorLayout: attend must be callable as attend(block, x, pos)"
            )
        if self.adaptor is not None and not callable(self.adaptor):
            raise TypeError(
                "AdaptorLayout: adaptor must be None or callable as "
                "adaptor(layout, dim, k)"
            )


@runtime_checkable
class Trunk(Protocol):
    """A frozen feed-forward model read at one tap. `name` identifies the model (a
    matcher refuses a checkpoint trained on another), `patch` its pixels per patch,
    `dim` its token width C. A trunk whose forward holds host tensors (a lean forward)
    gives `host_bytes(n, hw)`, their bytes over n views, for the host admission, and one
    that takes its images on the host sets `host_images` (the pipeline then gives them
    there. Without it, on the device)."""

    name: str
    patch: int
    dim: int

    def input_hw(self, h0: int, w0: int) -> tuple[int, int]:
        """The trunk input size (H, W) for an h0 x w0 image: multiples of `patch`."""
        ...

    def tokens(self, images: Tensor) -> TrunkTokens:
        """One forward over the view set `images` [N, 3, H, W] (RGB in [0, 1], at
        `input_hw`) -> its tokens."""
        ...

    def layout(self) -> AdaptorLayout:
        """The adaptor's steps, built from this trunk's own block class."""
        ...


@runtime_checkable
class Initializer(Protocol):
    """A model that predicts the initial geometry of a view set."""

    def init(
        self, images: Tensor, *, geometry_device: str | None = None
    ) -> InitGeometry:
        """One forward over `images` [N, 3, H, W] (RGB in [0, 1]) -> the geometry at the
        input size, computed on `geometry_device` (None: the images' device). Where it
        is computed is part of its bits."""
        ...


@runtime_checkable
class SharedForward(Trunk, Initializer, Protocol):
    """A trunk whose one forward gives both the tokens and the initial geometry.

    Optionally its init reads the images at an input size of its own: such a trunk
    also has `init_input_hw(h0, w0)` (weight-free, like `input_hw`), its `run` takes
    those images as `init_images=` and its geometry is at that size. A trunk may name
    the trunk loader whose token grid sizes its refiner canvas (`canvas_trunk`,
    "package.module:attribute")."""

    def run(
        self, images: Tensor, *, geometry_device: str | None = None
    ) -> tuple[TrunkTokens, InitGeometry]:
        """One forward over `images` -> (`tokens(images)`, `init(images)`), the geometry
        computed on `geometry_device` (None: the images' device)."""
        ...


@runtime_checkable
class Matcher(Protocol):
    """Dense matching on a trunk's tokens: per-view caches once per forward, then any
    edges among its views."""

    def view_caches(self, tokens: TrunkTokens) -> Any:
        """The per-view state `decode` reads (opaque to the run)."""
        ...

    def decode(self, cache: Any, edges: Tensor, *, chunk: int, out=None) -> Matches:
        """edges [E, 2] (source, target) as positions in the forward's view set ->
        coarse `Matches` ("logit"), decoded `chunk` edges at a time. `out`, passed on
        the large-scene route only: the (warp, logit) host tensors to write."""
        ...


@runtime_checkable
class Refiner(Protocol):
    """Refinement of coarse matches on an image canvas finer than the trunk input."""

    def view_features(self, canvas: Tensor) -> Any:
        """The per-view features `refine` reads, of `canvas` [N, 3, H, W] (RGB in [0,
        1])."""
        ...

    def refine(
        self,
        features: Any,
        canvas_hw: tuple[int, int],
        edges: Tensor,
        coarse: Matches,
        *,
        stride: int,
        chunk: int,
        store_hw: tuple[int, int] | None = None,
        store_transform=None,
        full_matches: Matches | None = None,
        hr_images=None,
        hr_hw: tuple[int, int] | None = None,
        hr_strides: tuple[int, ...] = (),
        hr_feature_cache: int = 32,
    ) -> Matches:
        """edges [E, 2] (positions in the canvas's views) and their coarse matches (any
        grid, "logit") -> refined `Matches` ("probability") on `store_hw` or the
        canvas divided by `stride`; `chunk` edges at a time. `store_transform`, when
        supplied, writes the final output slices from (field, probability, warp,
        certainty); the producer invokes it once per batch after its sigmoid.
        With `full_matches`, also fill those caller-owned buffers in edge order
        with the finest warps and probabilities before sampling the store grid."""
        ...


class TrunkLoader(Protocol):
    """`resolve(trunk_name)`: builds the trunk, a `SharedForward` (tokens and init in
    one forward), from its weights file. A loader whose `frame_attention_switch` is
    True takes the preset's `g2f`, the number of its first global blocks that run as
    per-frame attention. A loader whose `video` is False runs on photo collections
    only: a video preset is refused with it, by name, before it loads (absent: True,
    `dmap.pipeline.scene.load_front_end`). For --weights DIR, TRUNK_FILE and
    MATCHER_FILE name the checkpoints relative to DIR. A loader that takes the
    directory can omit the corresponding name."""

    def __call__(self, weights: Path, *, device: str, **options) -> SharedForward: ...

    patch: int

    def input_hw(self, h0: int, w0: int) -> tuple[int, int]:
        """Weight-free input sizing; the same rule the loaded trunk uses."""
        ...


class MatcherLoader(Protocol):
    """`resolve(matcher_name)`: builds a matcher from its checkpoint for `trunk`
    (refused, by name, when the checkpoint was trained on another trunk)."""

    def __call__(self, weights: Path, trunk: Trunk, *, device: str) -> Matcher: ...


class RefinerLoader(Protocol):
    """`resolve(refiner_name)`: builds a refiner from its weights for the canvas strides
    `strides` (coarsest first), the scale anchor `anchor` (pixels) and the torch.compile
    mode `compile_mode` (None: eager)."""

    def __call__(
        self,
        weights: Path,
        *,
        strides: tuple,
        anchor: int,
        compile_mode: str | None,
        device: str,
    ) -> Refiner: ...


class FrontEndMissing(ImportError):
    """A front end named by `resolve` is not installed."""


def _install_hint(module: str) -> str | None:
    """The install line of the front-end package `module` is, or is under (a key of
    `INSTALL_HINT`), else None."""
    for package, hint in INSTALL_HINT.items():
        if module == package or module.startswith(package + "."):
            return hint
    return None


def resolve(name: str) -> Any:
    """The object `name` = "package.module:attribute" names, its module imported now
    (never at dmap's import). A missing package raises `FrontEndMissing` with its
    install line; a missing attribute raises AttributeError."""
    module, sep, attr = name.partition(":")
    if not sep or not module or not attr:
        raise ValueError(f"front-end name {name!r}: want 'package.module:attribute'")
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as e:
        root = module.split(".")[0]
        hint = _install_hint(module)
        if e.name != root and (hint is None or (e.name or root).startswith(root)):
            # the package is installed: the error names its missing module or dependency
            raise
        # the package, or a package the front end's extra installs, is missing
        hint = hint or f"install the package that provides {module!r}"
        raise FrontEndMissing(
            f"front end {name!r}: package {e.name!r} is not installed: {hint}"
        ) from e
    if not hasattr(mod, attr):
        raise AttributeError(
            f"front end {name!r}: module {module!r} has no attribute {attr!r}"
        )
    return getattr(mod, attr)
