# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Projective depth fusion (step B) of the blended depths with frozen cameras: the cast
and vote of every pixel, the ray line search for pixels without informative support,
its re-fuse, and the move cap back to the blended depth. Cameras with distortion
(`BlendResult.camera`) cast through their model (the caster's `Lens`): a cell outside
a view's unprojection domain is no depth (0)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import torch

from .kernels import (
    CastConfig,
    cameras,
    candidate_views,
    fuse,
    rescue,
    runs_on,
)

from .bank import _refuse, view_step
from .blend import BlendResult


@dataclass(frozen=True)
class FusionConfig:
    """Step B's settings: the caster's, then the rescue (a ray line search over
    `rescue_hyp` log-spaced depths within a factor `rescue_span`, for the pixels with no
    informative support, or with no support at all when `rescue_informative` is False)
    and the cap (a pixel moved more than `max_move` in |log depth| keeps its blended
    depth; 0 = off)."""

    cast: CastConfig = field(default_factory=CastConfig)
    rescue: bool = True
    rescue_informative: bool = True
    rescue_span: float = 1.35
    rescue_min_views: int = 2
    rescue_hyp: int = 96
    rescue_tol: float = 0.02
    max_move: float = 0.3
    visibility: bool = False

    def __post_init__(self):
        if math.isnan(self.max_move) or self.max_move < 0:
            raise ValueError(
                f"FusionConfig.max_move={self.max_move}: the cap needs a |log depth| "
                "limit >= 0; set 0 to turn the cap off"
            )


@dataclass(frozen=True)
class FusionResult:
    """Fused depths and relative sigma (and sigma in percent, as the chain writes it),
    the support count of the first cast, the rescue masks (`need`: pixels searched,
    `found`: a hypothesis passed, `took`: its re-fuse had support and was kept) and the
    pixels the move cap returned to the blended depth."""

    depths: torch.Tensor
    sigma: torch.Tensor
    sigma_pct: torch.Tensor
    n_support: torch.Tensor
    rescue_need: torch.Tensor
    rescue_found: torch.Tensor
    rescue_took: torch.Tensor
    capped: torch.Tensor
    overlap: torch.Tensor
    timings: dict[str, float]
    n_violation: torch.Tensor | None = None


def _clock(device: torch.device, enabled: bool) -> float:
    if enabled and device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def require_device(device: torch.device | str, where: str) -> None:
    """Refuse a device the default fuser's kernels cannot launch on."""
    device = torch.device(device)
    if not runs_on(device):
        raise _refuse(
            where, str(device),
            "the default fuser launches Triton kernels, which need a CUDA device",
            "pass a CUDA device, or a fuser that runs on this device through "
            "run_dense_prep(fuser=...)", code="setting",
        )  # fmt: skip


@torch.no_grad()
def fuse_depth(
    blend: BlendResult, *, config: FusionConfig = FusionConfig(),
    time_stages: bool = False, views_per_piece=None,
) -> FusionResult:  # fmt: skip
    """Fuse the blended depths `blend.depths` (cameras from `blend`) with the blend's
    calibrated sigma map `blend.sigma_pct` (percent). Needs a CUDA device."""
    blend.validate()
    dev = blend.depths.device
    require_device(dev, "fusion.fuse_depth")
    depth = blend.depths.to(dev, torch.float32)
    cfg, tm = config.cast, {}
    R, t, K, size = cameras(blend.R, blend.t, blend.K, blend.image_size, dev)
    lens = None
    if blend.camera is not None:
        lens = blend.camera.caster_lens(blend.image_size, depth.shape[1:], dev)
        depth = torch.where(lens.domain, depth, torch.zeros_like(depth))
        lens = replace(lens, domain=None)  # all later passes preserve these zeros
    sigma = blend.sigma_pct.to(dev, torch.float32) / 100.0
    # A split re-vote retains fused depth and rescue data (10), read
    # maps (8) and two cast outputs (6). Also allow three overlap arrays
    # and one target's rays and pair of scores per rescue hypothesis.
    n, h, w = depth.shape
    target = 160 + (8 * config.rescue_hyp if config.rescue else 0)
    step = view_step(
        dev,
        depth.shape,
        24,
        # Visibility retains the first overlap and the completed masks.
        fixed=28 if config.visibility else 24,
        extra=(16 if config.visibility else 12) * n * n + target * h * w,
        views_per_piece=views_per_piece,
    )
    split = step < len(depth)
    t0 = _clock(dev, time_stages)
    overlap = candidate_views(R, t, K, size, depth, cfg, lens, step)
    tc = _clock(dev, time_stages)
    # B reads the sigma and support counts only: the other cast outputs are not kept
    inf = config.rescue and config.rescue_informative
    keys = ("sigma", "n_support", "n_support_inf") if inf else ("sigma", "n_support")
    base = fuse(
        R, t, K, size, depth, sigma, cfg, overlap=overlap, outputs=keys,
        lens=lens, step=step,
    )  # fmt: skip
    t1 = _clock(dev, time_stages)
    tm["candidates_s"], tm["cast_s"] = tc - t0, t1 - tc
    fused = base.pop("depth")
    if config.rescue:
        ok0 = torch.isfinite(depth) & (depth > cfg.min_depth) & (depth < cfg.max_depth)
        support = base.pop("n_support_inf") if inf else base["n_support"]
        need = ok0 & (support == 0)
        del support, ok0
        if split:
            for name in ("sigma", "n_support"):
                base[name] = base[name].cpu()
        start, found = rescue(
            R, t, K, size, fused, need, base["overlap"], cfg, n_hyp=config.rescue_hyp,
            span=config.rescue_span, min_views=config.rescue_min_views,
            tol=config.rescue_tol, sigma=sigma if config.rescue_informative else None,
            lens=lens, step=step,
        )  # fmt: skip
        t2 = _clock(dev, time_stages)
        # found pixels re-vote from their found depth, their own estimate dropped
        # (sigma inf, also where peers read them); the read maps stay the first fuse's,
        # and B keeps the first fuse's sigma
        sigma.masked_fill_(found, torch.inf)
        torch.where(found, start, depth, out=start)
        res2 = fuse(
            R, t, K, size, start, sigma, cfg,
            source_depth=fused, overlap=base["overlap"], outputs=("n_support",),
            lens=lens, step=step,
        )  # fmt: skip
        del start
        took = found & (res2["n_support"] > 0)
        fused = torch.where(took, res2["depth"], fused)
        del res2
        t3 = _clock(dev, time_stages)
        tm["rescue_s"], tm["refuse_s"] = t2 - t1, t3 - t2
    else:
        need = found = took = torch.zeros_like(depth, dtype=torch.bool)
    del sigma
    t3 = _clock(dev, time_stages)
    capped = torch.zeros_like(need)
    if config.max_move > 0:
        capped = (fused / depth).log().abs() > config.max_move
        fused = torch.where(capped, depth, fused)
        took = took & ~capped
    sigma_f = base["sigma"].to(dev)
    end = _clock(dev, time_stages)
    tm["cap_s"] = end - t3
    violations = None
    if config.visibility:
        # Recompute candidate views on the final maps, with a fixed source-ray gate.
        vis = replace(cfg, gate_k=0.0, assoc=0.01, source_units=True)
        violations = fuse(
            R, t, K, size, fused, sigma_f, vis, lens=lens, step=step,
            outputs=("n_violation",),
        )["n_violation"]  # fmt: skip
        sigma_f.masked_fill_(violations > 0, torch.inf)
        tm["visibility_s"] = _clock(dev, time_stages) - end
    out_pct = sigma_f * 100
    return FusionResult(
        fused, sigma_f, out_pct, base["n_support"].to(dev), need, found, took, capped,
        base["overlap"], tm, violations,
    )  # fmt: skip


@dataclass(frozen=True)
class DepthFuser:
    """Default projective fusion stage (step B)."""

    config: FusionConfig = field(default_factory=FusionConfig)
    time_stages: bool = False
    views_per_piece: int | None = None

    def __call__(self, blend: BlendResult) -> FusionResult:
        return fuse_depth(
            blend,
            config=self.config,
            time_stages=self.time_stages,
            views_per_piece=self.views_per_piece,
        )
