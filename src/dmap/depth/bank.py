# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Typed frozen-BA bank and stored-scene reader for the dense post-BA stages. A view's
camera is its K (R, t camera_from_world, K, image size), or with distortion a
`dsolve.cameras` model beside it (`camera`, `lens.ViewCameras`; K its pinhole part)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
import torch

from dsolve import Refusal, Refused

from dmap.pipeline.large_scene import device_free_bytes

from .lens import ViewCameras, check_camera

ArrayLike: TypeAlias = np.ndarray | torch.Tensor


def view_step(device, shape, work, *, fixed=0, extra=0, views_per_piece=None):
    """Views that fit beside live allocations. Work and fixed are bytes per
    piece cell and per scene cell respectively, extra is in bytes.
    A test can request a particular boundary."""
    n, h, w = shape
    if views_per_piece is not None:
        if views_per_piece < 1:
            raise ValueError("views_per_piece must be positive")
        return min(n, views_per_piece)
    if torch.device(device).type != "cuda":
        return n
    free = device_free_bytes(device)
    # Exclude fragments that cannot be returned to CUDA. Keep a third
    # of the rest for launches and new splits of large contiguous blocks
    # (notably during sorting), even when all views appear to fit.
    free -= torch.cuda.memory_stats(device).get("inactive_split_bytes.all.current", 0)
    room = free * 2 // 3 - fixed * n * h * w - extra
    return min(n, max(1, room // (work * h * w)))


def pieces(n, step):
    return [slice(i, min(i + step, n)) for i in range(0, n, step)]


def _shape(x: ArrayLike) -> tuple[int, ...]:
    return tuple(int(s) for s in x.shape)


def _as_numpy(x: ArrayLike) -> np.ndarray:
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _to_device(
    x: ArrayLike, device: torch.device, dtype: torch.dtype | None = None
) -> torch.Tensor:
    if torch.is_tensor(x):
        return (
            x.to(device=device, dtype=dtype)
            if dtype is not None
            else x.to(device=device)
        )
    t = torch.from_numpy(np.ascontiguousarray(x))
    return (
        t.to(device=device, dtype=dtype) if dtype is not None else t.to(device=device)
    )


def _refuse(
    where: str, requested: str, reason: str, change: str, code: str = "data"
) -> Refused:
    return Refused([Refusal(code, where, requested, reason, change)])


def check_views(
    c: list, owner: str, v: int, R, t, K, image_size, names, camera=None
) -> None:
    """Add a refusal for each per-view camera array of `owner` that does not hold `v`
    views, and where its `camera` (`ViewCameras`) has another count or K is not its
    pinhole part."""
    for name, arr, exp in (
        ("R", R, (v, 3, 3)), ("t", t, (v, 3)), ("K", K, (v, 3, 3)),
        ("image_size", image_size, (v, 2)),
    ):  # fmt: skip
        if _shape(arr) != exp:
            c.append(Refusal("data", f"{owner}.{name}", str(_shape(arr)),
                             f"expected {exp}", f"reshape {name}"))  # fmt: skip
    if len(names) != v:
        c.append(Refusal("data", f"{owner}.image_names", str(len(names)),
                         f"expected {v} names", "match view count"))  # fmt: skip
    check_camera(c, owner, v, K, camera)


@dataclass(frozen=True)
class PriorBank:
    """Feed-forward depth prior per view: target depth, confidence, log scales and
    weight."""

    dhat: ArrayLike
    conf: ArrayLike
    log_scale: ArrayLike
    lam: float
    mode: str = "log_scale"

    def __post_init__(self):
        c = []
        if self.mode != "log_scale":
            c.append(
                Refusal(
                    "setting",
                    "PriorBank.mode",
                    repr(self.mode),
                    "only 'log_scale' is supported",
                    "set mode='log_scale'",
                )
            )
        ds, cs, ls = _shape(self.dhat), _shape(self.conf), _shape(self.log_scale)
        if len(ds) != 3:
            c.append(
                Refusal(
                    "data",
                    "PriorBank.dhat",
                    str(ds),
                    "expected 3-D (V, H, W)",
                    "pass a (V, H, W) depth prior",
                )
            )
        if cs != ds:
            c.append(
                Refusal(
                    "data",
                    "PriorBank.conf",
                    str(cs),
                    f"must match dhat {ds}",
                    "align conf shape with dhat",
                )
            )
        if len(ds) == 3 and ls != (ds[0],):
            c.append(
                Refusal(
                    "data",
                    "PriorBank.log_scale",
                    str(ls),
                    f"expected ({ds[0]},)",
                    "pass one log scale per view",
                )
            )
        if not math.isfinite(float(self.lam)):
            c.append(
                Refusal(
                    "setting",
                    "PriorBank.lam",
                    repr(self.lam),
                    "lam must be finite",
                    "pass a finite float",
                )
            )
        if c:
            raise Refused(c)


@dataclass(frozen=True)
class FrozenBank:
    """Per-view frozen-BA depths, curvature H, probe statistics (B, n), cameras and
    prior. `camera`: None where K is the camera (a model without distortion), else the
    views' `ViewCameras`, every stage projecting through its model."""

    depths: ArrayLike
    H: ArrayLike
    B: ArrayLike
    n: ArrayLike
    R: ArrayLike
    t: ArrayLike
    K: ArrayLike
    image_size: ArrayLike
    image_names: tuple[str, ...]
    prior: PriorBank
    camera: ViewCameras | None = None

    def __post_init__(self):
        object.__setattr__(
            self, "image_names", tuple(str(nm) for nm in self.image_names)
        )
        c, ds = [], _shape(self.depths)
        d_dt = (
            self.depths.dtype
            if torch.is_tensor(self.depths)
            else np.dtype(self.depths.dtype)
        )
        if d_dt not in (torch.float32, np.float32):
            c.append(
                Refusal(
                    "data",
                    "FrozenBank.depths",
                    str(d_dt),
                    "expected float32 depths",
                    "pass float32 depths",
                )
            )
        if len(ds) != 3 or ds[0] < 1 or ds[1] < 2 or ds[2] < 2:
            c.append(
                Refusal(
                    "data",
                    "FrozenBank.depths",
                    str(ds),
                    "expected (V, H, W) with V>=1, H>=2, W>=2",
                    "pass valid depth maps",
                )
            )
        else:
            v = ds[0]
            for name, arr in (
                ("H", self.H),
                ("B", self.B),
                ("n", self.n),
                ("prior.dhat", self.prior.dhat),
            ):
                if _shape(arr) != ds:
                    c.append(
                        Refusal(
                            "data",
                            f"FrozenBank.{name}",
                            str(_shape(arr)),
                            f"must match depths {ds}",
                            f"align {name}",
                        )
                    )
            check_views(
                c, "FrozenBank", v, self.R, self.t, self.K, self.image_size,
                self.image_names, self.camera,
            )  # fmt: skip
        if c:
            raise Refused(c)


@dataclass(frozen=True)
class DeviceBank:
    """Uploaded per-view arrays ready for calibration, prior scaling and depth
    blending."""

    depths: torch.Tensor
    sigma_raw: torch.Tensor
    B: torch.Tensor
    n: torch.Tensor
    R: np.ndarray
    t: np.ndarray
    K: np.ndarray
    image_size: np.ndarray
    image_names: tuple[str, ...]
    prior: PriorBank
    device: torch.device
    camera: ViewCameras | None = None

    def __post_init__(self):
        if self.depths.dtype != torch.float32:
            raise _refuse(
                "DeviceBank.depths",
                str(self.depths.dtype),
                "expected float32 depths",
                "pass float32 depths",
            )


def load_frozen_bank(run: Path | str, lite: Path | str) -> FrozenBank:
    """Read one stored frozen-BA scene from `run` and `lite` on the host (no CUDA)."""
    run_p, lite_p = Path(run), Path(lite)
    manifest = json.loads((run_p / "snapshots/manifest.json").read_text())
    if not manifest or not manifest[-1].get("file"):
        raise _refuse(
            "manifest",
            repr(manifest[-1] if manifest else None),
            "missing final snapshot file",
            "check snapshots/manifest.json",
        )
    snap = torch.load(
        run_p / "snapshots" / manifest[-1]["file"],
        map_location="cpu",
        weights_only=True,
    )
    image_names = tuple(str(nm) for nm in snap["image_names"])
    base_names = tuple(Path(nm).name for nm in image_names)
    depths = snap["depths"].numpy()
    if depths.dtype != np.float32:
        raise _refuse(
            "snapshot.depths",
            str(depths.dtype),
            "expected float32 depths",
            "save float32 snapshot depths",
        )
    with np.load(run_p / "point_info.npz") as z:
        H = np.stack([z[nm] for nm in base_names])
    with np.load(lite_p / "probe.npz") as z:
        probe_names = [str(nm) for nm in z["names"]]
        B, n = z["B"], z["n"]
    exp_probe = (len(probe_names), *depths.shape[1:])
    if tuple(B.shape) != exp_probe:
        raise _refuse(
            "probe.B",
            str(tuple(B.shape)),
            f"expected {exp_probe}",
            "align probe.npz B with names",
        )
    if tuple(n.shape) != exp_probe:
        raise _refuse(
            "probe.n",
            str(tuple(n.shape)),
            f"expected {exp_probe}",
            "align probe.npz n with names",
        )
    missing = [nm for nm in base_names if nm not in probe_names]
    if missing:
        raise _refuse(
            "probe.names",
            repr(missing),
            "snapshot view missing from probe.npz",
            "provide probe stats for every view",
        )
    order = np.asarray([probe_names.index(nm) for nm in base_names], dtype=np.int64)
    B, n = B[order], n[order]
    with np.load(run_p / "prior.npz") as z:
        prior = PriorBank(
            z["dhat"], z["conf"], z["log_scale"], float(z["lam"]), str(z["mode"])
        )
    return FrozenBank(
        depths,
        H,
        B,
        n,
        snap["R"].numpy(),
        snap["t"].numpy(),
        snap["K"].numpy(),
        snap["image_size"].numpy(),
        image_names,
        prior,
    )


def working_dtype(precision: str) -> torch.dtype:
    """The selected arithmetic type of a dense stage."""
    if precision not in ("float64", "float32"):
        raise ValueError(f"expected float64 or float32 precision, got {precision!r}")
    return torch.float64 if precision == "float64" else torch.float32


@torch.no_grad()
def upload_bank(
    bank: FrozenBank,
    device: str | torch.device = "cuda",
    *,
    precision: str = "float32",
    views_per_piece=None,
) -> DeviceBank:
    """Move a `FrozenBank` onto `device` and derive `sigma_raw` in the selected
    precision. With a `camera`, the bank meets its lens here: a cell outside the
    unprojection domain (`ViewCameras.domain`) is no depth (depth, H, B and n 0, as
    `solve_frozen` leaves it), so no stage after sees it."""
    dev, out = torch.device(device), None
    if bank.camera is not None:
        hw = _shape(bank.depths)[1:]
        out = ~bank.camera.domain(hw, _as_numpy(bank.image_size), dev)

    def up(x: ArrayLike) -> torch.Tensor:
        t = _to_device(x, dev)
        return t if out is None else t.masked_fill(out, 0)

    dtype = working_dtype(precision)
    # A split holds the destination alongside four double planes
    # and the validity mask in the piece (33 bytes before rounding).
    step = view_step(dev, bank.H.shape, 34, fixed=8, views_per_piece=views_per_piece)
    parts = pieces(len(bank.H), step)
    if len(parts) > 1:
        sigma_raw = torch.empty(bank.H.shape, dtype=dtype, device=dev)
    for sl in parts:
        H = _to_device(bank.H[sl], dev, dtype)
        if out is not None:
            H = H.masked_fill(out[sl], 0)
        block = torch.where(
            torch.isfinite(H) & (H > 0),
            1.0 / torch.sqrt(H),
            torch.full_like(H, float("inf")),
        )
        if len(parts) > 1:
            sigma_raw[sl] = block
        else:
            sigma_raw = block
        del H, block
    return DeviceBank(
        up(bank.depths),
        sigma_raw,
        up(bank.B),
        up(bank.n),
        _as_numpy(bank.R),
        _as_numpy(bank.t),
        _as_numpy(bank.K),
        _as_numpy(bank.image_size),
        bank.image_names,
        bank.prior,
        dev,
        bank.camera,
    )
