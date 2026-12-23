# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Calibration, prior scaling, depth blending and fusion for one scene."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, replace
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from .bank import DeviceBank, FrozenBank, PriorBank, upload_bank, working_dtype
from .blend import MIN_PRECISE_PX, BlendResult, DepthBlender
from .calibrate import CalResult, SigmaCalibrator, _map_dtype, unobserved_query_cells
from .fusion import DepthFuser, FusionResult, require_device
from .prior_scale import PerViewPriorScaler, PriorScaleResult

_log = logging.getLogger(__name__)


@runtime_checkable
class Calibrator(Protocol):
    """Calibration stage: device bank + run RNG -> calibrated sigma map and params."""

    def __call__(self, bank: DeviceBank, rng: np.random.Generator) -> CalResult: ...


@runtime_checkable
class PriorScaler(Protocol):
    """Per-view prior scale stage: device bank + sigma map (%) -> scaled prior."""

    def __call__(
        self, bank: DeviceBank, sigma_pct: torch.Tensor
    ) -> PriorScaleResult: ...


@runtime_checkable
class Blender(Protocol):
    """Value-prior blend stage: device bank + sigma map (%) + prior -> blended
    depths."""

    def __call__(
        self, bank: DeviceBank, sigma_pct: torch.Tensor, prior: PriorBank
    ) -> BlendResult: ...


@runtime_checkable
class Fuser(Protocol):
    """Fusion stage: blended depths, their cameras and sigma map (%) -> fused
    depths."""

    def __call__(self, blend: BlendResult) -> FusionResult: ...


@dataclass(frozen=True)
class DensePrecision:
    """Resolved arithmetic of one run; None means an opaque custom stage.

    Resolve once before execution and retain this value with saved outputs.
    A DeviceBank must already have the requested raw-sigma precision.
    """

    bank_precision: str
    pair_precision: str | None
    depth_storage: str | None
    fit_precision: str | None
    map_precision: str | None
    prior_precision: str | None

    @classmethod
    def resolve(cls, bank, bank_precision, calibrator, prior_scaler):
        """Resolve and validate the effective built-in stage settings."""
        dtype = working_dtype(bank_precision)
        if isinstance(bank, DeviceBank) and bank.sigma_raw.dtype != dtype:
            raise ValueError(
                f"bank_precision={bank_precision!r} cannot apply to DeviceBank "
                f"with sigma_raw.dtype={bank.sigma_raw.dtype}; upload the FrozenBank "
                "with the requested precision or select the existing dtype"
            )
        cal = isinstance(calibrator, SigmaCalibrator)
        values = [
            getattr(calibrator, name) if cal else None
            for name in (
                "pair_precision",
                "depth_storage",
                "fit_precision",
                "map_precision",
            )
        ]
        prior = (
            prior_scaler.precision
            if isinstance(prior_scaler, PerViewPriorScaler)
            else None
        )
        if values[-1] is not None:
            _map_dtype(values[-1])
        for value in (*values[:-1], prior):
            if value is not None:
                working_dtype(value)
        return cls(bank_precision, *values, prior)


@dataclass(frozen=True)
class DensePrepResult:
    """Outputs of calibration, per-view prior scaling, blending and fusion of one
    scene."""

    calibration: CalResult
    prior_scale: PriorScaleResult
    blend: BlendResult
    fusion: FusionResult
    timings: dict[str, float]
    precision: DensePrecision

    @property
    def resolved_config(self) -> dict:
        """Serializable precision settings used by this run."""
        mode = self.precision.map_precision
        guard = (
            None
            if mode is None
            else ("not_applicable_float32" if mode == "float32" else "active")
        )
        return {"precision": asdict(self.precision), "sigma_map_guard": guard}

    @property
    def provenance(self) -> dict:
        """Effective arithmetic to retain alongside the output arrays."""
        return self.resolved_config


def _sync(device: torch.device, enabled: bool) -> None:
    if enabled and device.type == "cuda":
        torch.cuda.synchronize(device)


def run_dense_prep(
    bank: FrozenBank | DeviceBank,
    rng: np.random.Generator,
    *,
    device: str | torch.device = "cuda",
    calibrator: Calibrator | None = None,
    prior_scaler: PriorScaler | None = None,
    blender: Blender | None = None,
    fuser: Fuser | None = None,
    time_stages: bool = False,
    bank_precision: str = "float32",
) -> DensePrepResult:
    """Run calibration, prior scaling, depth blending and fusion and return their
    typed outputs. Depth arithmetic defaults to float32; each precision option
    also accepts float64. Map precision also accepts float32_power64 for a guarded
    wide final power on device. Float32 maps record the guard as not applicable.
    Integer reductions and scalar fit accumulators stay wide.
    A pre-uploaded bank must match bank_precision. The result records the resolved
    settings; custom stages have unknown (None) precision in that record.

    Seed `numpy.random.default_rng(0)` per scene for reproducible subsets. A shared
    generator instead draws calibration samples in scene order.

    The default fuser (`DepthFuser`, omitted or passed) launches Triton kernels and
    needs a CUDA device: on another device pass a `fuser` that runs there. With the
    default blender the bank's device is the blend's, and a bank the fuser cannot
    take (its device, or a camera model the caster does not project,
    `ViewCameras.caster_kind`) is refused before any stage runs; with another blender
    the fuser decides on the blend it receives.

    Calibration uses all valid cells unless the blend would refuse on that map.
    In that case it uses only observed cells. With a `SigmaCalibrator` and a
    `DepthBlender` (every built-in route) the blender's own refusal
    (`DepthBlender.precise_views`) runs after prior scaling on the
    arrays the blend is about to receive. Where no view has `MIN_PRECISE_PX` precise
    pixels, the calibrator runs again on observed cells only from the rng state before
    the initial draw and repeats prior scaling (`timings["reanchor_s"]`). The result's
    calibration then names the anchor and both b_med values, and a warning says so
    (and whether the observed anchor's map leaves the blend a precise view, else it
    refuses as before). Where every query cell is observed, both anchors would draw
    the same cells, so the all-cell anchor stays, a warning says why and the blend
    refuses. Another calibrator or blender has no refusal to evaluate here, and its
    calibration is used as it comes.
    """
    cal_fn = SigmaCalibrator() if calibrator is None else calibrator
    pv_fn = PerViewPriorScaler() if prior_scaler is None else prior_scaler
    bl_fn = DepthBlender() if blender is None else blender
    fu_fn = DepthFuser(time_stages=time_stages) if fuser is None else fuser
    precision = DensePrecision.resolve(bank, bank_precision, cal_fn, pv_fn)
    timings: dict[str, float] = {}
    owns_bank = not isinstance(bank, DeviceBank)
    if not owns_bank:
        dev_bank, timings["upload_s"] = bank, 0.0
    else:
        dev = torch.device(device)
        _sync(dev, time_stages)
        t0 = time.perf_counter()
        dev_bank = upload_bank(bank, dev, precision=precision.bank_precision)
        _sync(dev_bank.device, time_stages)
        timings["upload_s"] = time.perf_counter() - t0
    dev = dev_bank.device
    if blender is None and isinstance(fu_fn, DepthFuser):
        require_device(dev, "run_dense_prep")
        if dev_bank.camera is not None:  # a model the caster does not project
            dev_bank.camera.caster_kind()
    reanchor = isinstance(cal_fn, SigmaCalibrator) and isinstance(bl_fn, DepthBlender)
    state = rng.bit_generator.state if reanchor else None
    t0 = time.perf_counter()
    cal = cal_fn(dev_bank, rng)
    _sync(dev, time_stages)
    timings["cal_s"] = time.perf_counter() - t0
    if owns_bank:
        dev_bank = replace(
            dev_bank,
            sigma_raw=torch.empty(0, dtype=dev_bank.sigma_raw.dtype, device=dev),
            B=torch.empty(0, dtype=dev_bank.B.dtype, device=dev),
            n=torch.empty(0, dtype=dev_bank.n.dtype, device=dev),
        )
    t0 = time.perf_counter()
    pv = pv_fn(dev_bank, cal.sigma_pct)
    _sync(dev, time_stages)
    timings["prior_scale_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    if reanchor and bl_fn.precise_views(dev_bank, cal.sigma_pct, pv.prior) == 0:
        # the calibration's arrays dropped above come back from the host bank
        full = (
            replace(
                upload_bank(bank, dev, precision=precision.bank_precision),
                depths=dev_bank.depths,
            )
            if owns_bank
            else dev_bank
        )
        b_all = cal.params.b_med
        if unobserved_query_cells(full) == 0:
            del full
            _log.warning(
                "sigma calibration: all cells (b_med %.6g) leaves the blend no "
                "view with >= %d precise pixels, and every query cell is observed, so "
                "the observed-only anchor would draw the same cells: not re-anchored",
                b_all,
                MIN_PRECISE_PX,
            )
        else:
            del cal, pv
            rng.bit_generator.state = state
            cal = replace(cal_fn(full, rng, observed_only=True), b_med_all=b_all)
            del full
            pv = pv_fn(dev_bank, cal.sigma_pct)
            left = bl_fn.precise_views(dev_bank, cal.sigma_pct, pv.prior)
            _log.warning(
                "sigma calibration: all cells (b_med %.6g) leaves the blend no "
                "view with >= %d precise pixels: anchored on observed cells (b_med "
                "%.6g)%s",
                b_all,
                MIN_PRECISE_PX,
                cal.params.b_med,
                "" if left else ", which leaves none either: the blend refuses",
            )
        _sync(dev, time_stages)
        timings["reanchor_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
    bl = bl_fn(dev_bank, cal.sigma_pct, pv.prior)
    _sync(dev, time_stages)
    timings["blend_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    del dev_bank
    fu = fu_fn(bl)
    _sync(dev, time_stages)
    timings["fuse_s"] = time.perf_counter() - t0
    return DensePrepResult(cal, pv, bl, fu, timings, precision)
