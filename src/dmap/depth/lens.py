# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Each view's camera on the frozen-pose dense route beyond its K: a `dsolve.cameras`
model and its parameter rows (`ViewCameras`), and the geometry the dense stages read
through it.

A camera without distortion (PINHOLE, SIMPLE_PINHOLE) is its K: a bank of such cameras
carries no `ViewCameras` (its `camera` is None) and every stage keeps its pinhole
arithmetic. For any other model the stages lift a grid cell's pixel through the model's
`unproject` (its converged Newton count) to the z = 1 ray, and reproject a camera-frame
point through its `project`. Depth is z-depth along that ray, the convention the library
and the pinhole code share. Validity:

    lift       the pixel lies in the model's unprojection domain (`unproject`'s
               predicate, and a finite ray): a cell outside it is no depth
               (`ViewCameras.domain`)
    reproject  the point is in front of the camera (z > 0 and the model's own
               predicate) and within the camera's reach: its normalised radius
               x^2 + y^2 (x = X / Z, y = Y / Z) below `ViewCameras.reach`, the largest
               of the image's own rays, so a point past a lens's fold (where a
               polynomial turns back into the image) never lands on a pixel

The fused caster (`dmap.depth.kernels`) projects in its own kernels: it takes
the lens families `CASTER_KINDS` names, and a bank of another model is refused before
any stage runs (`caster_kind`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from dsolve import Refusal, Refused
from dsolve.cameras import MODELS, CameraModel

from .kernels import LENS_PERSPECTIVE, Lens

#: the reach's margin over the largest ray of the image: a point at the image's edge
#: in the caster's float32 rounding stays inside
REACH_MARGIN = 1e-4
#: the lattice over the image whose rays (with the border's) give the reach
REACH_LATTICE = 257
#: lens family -> the caster's lens kind (`dmap.depth.kernels`): the
#: perspective family's distortion (OPENCV's radial k1, k2 and tangential p1, p2; its
#: other members lack some at 0)
CASTER_KINDS = {"perspective": LENS_PERSPECTIVE}
#: the perspective distortion's parameters in the caster's record order
PERSPECTIVE_DIST = ("k1", "k2", "p1", "p2")


def _host(a) -> np.ndarray:
    return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)


def _refuse(where: str, requested: str, reason: str, change: str, code: str = "data"):
    return Refused([Refusal(code, where, requested, reason, change)])


def has_distortion(model: str) -> bool:
    """Whether `model` (a `dsolve.cameras` name) is more than its K."""
    return bool(MODELS[model].dist)


def pinhole_part(model: str, params) -> np.ndarray:
    """(n, 3, 3) float64 K of `model`'s parameter rows (n, P): its focal lengths and
    principal point, the camera itself for a model without distortion."""
    names, p = MODELS[model].params, np.asarray(params, dtype=np.float64)
    fx = p[:, names.index("fx" if "fx" in names else "f")]
    fy = p[:, names.index("fy" if "fy" in names else "f")]
    K = np.zeros((len(p), 3, 3))
    K[:, 0, 0], K[:, 1, 1], K[:, 2, 2] = fx, fy, 1
    K[:, 0, 2], K[:, 1, 2] = p[:, names.index("cx")], p[:, names.index("cy")]
    return K


@dataclass(frozen=True)
class ViewCameras:
    """Per view, the camera as a `dsolve.cameras` model with distortion (`model`, one for
    every view, as `DenseInputs.camera_model`) and its parameter row (`params` (V, P)
    float64 in the model's COLMAP order). A bank's K stays the model's pinhole part
    (`pinhole_part`), its focal lengths and principal point."""

    model: str
    params: np.ndarray

    def __post_init__(self):
        c = []
        if self.model not in MODELS:
            c.append(Refusal("data", "ViewCameras.model", repr(self.model),
                  f"one of {sorted(MODELS)}", "name a dsolve.cameras model"))  # fmt: skip
            if c:
                raise Refused(c)
        if not has_distortion(self.model):
            c.append(Refusal(
                "data", "ViewCameras.model", self.model,
                "a camera without distortion is its K: the bank carries none",
                "pass camera=None and the K",
            ))  # fmt: skip
        p = np.asarray(_host(self.params), dtype=np.float64)
        P = len(MODELS[self.model].params)
        if p.ndim != 2 or p.shape[1] != P:
            c.append(Refusal("data", "ViewCameras.params", str(p.shape),
                  f"(V, {P}) rows of {self.model}", "pass one row a view"))  # fmt: skip
        elif not np.isfinite(p).all():
            c.append(Refusal("data", "ViewCameras.params", "non-finite",
                  "finite parameters", "pass the solved cameras"))  # fmt: skip
        if c:
            raise Refused(c)
        object.__setattr__(self, "params", p)

    @property
    def camera_model(self) -> CameraModel:
        return MODELS[self.model]

    def __len__(self) -> int:
        return len(self.params)

    def theta(self, i: int) -> list:
        """View `i`'s parameters as Python floats (float64)."""
        return [float(x) for x in self.params[i]]

    def K(self) -> np.ndarray:
        return pinhole_part(self.model, self.params)

    def lift(self, i: int, u, v) -> tuple:
        """(x, y, valid): the z = 1 ray of view `i`'s pixels (u, v) (tensors) through
        the model's converged unprojection, valid in its domain with a finite ray."""
        ray, ok = self.camera_model.unproject([u, v], self.theta(i))
        x, y = ray[0], ray[1]
        ok = (
            torch.as_tensor(ok, device=x.device) & torch.isfinite(x) & torch.isfinite(y)
        )
        return x, y, ok

    def project(self, j: int, X, Y, Z, reach) -> tuple:
        """(u, v, valid): view `j`'s pixel of the camera-frame points (X, Y, Z)
        (tensors), COLMAP's plain division, valid in front (Z > 0 and the model's own
        predicate) and within `reach[j]` (`reach`)."""
        (u, v), front = self.camera_model.project([X, Y, Z], self.theta(j), None)
        x, y = X / Z, Y / Z
        ok = torch.as_tensor(front, device=X.device) & (Z > 0)
        return u, v, ok & (x * x + y * y < float(reach[j]))

    def _rows(self, image_size) -> tuple:
        """The distinct (parameter row, image size) pairs and each view's index."""
        size = np.asarray(_host(image_size), dtype=np.float64)
        keys = np.concatenate([self.params, size], 1)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        return uniq, inv.reshape(-1)

    def reach(self, image_size) -> np.ndarray:
        """(V,) float64: per view the largest normalised radius^2 of the image's own
        rays (its border at every pixel and a lattice over it, those in the
        unprojection domain), times 1 + `REACH_MARGIN`. Refused for a camera with no
        pixel in its domain."""
        uniq, inv = self._rows(image_size)
        P, out = self.params.shape[1], np.empty(len(uniq))
        for k, row in enumerate(uniq):
            w, h = float(row[P]), float(row[P + 1])
            n = REACH_LATTICE
            eu = torch.linspace(0.0, w, max(n, int(w) + 1), dtype=torch.float64)
            ev = torch.linspace(0.0, h, max(n, int(h) + 1), dtype=torch.float64)
            gv, gu = torch.meshgrid(
                torch.linspace(0.0, h, n, dtype=torch.float64),
                torch.linspace(0.0, w, n, dtype=torch.float64),
                indexing="ij",
            )
            u = torch.cat([eu, eu, torch.zeros_like(ev), torch.full_like(ev, w)])
            v = torch.cat([torch.zeros_like(eu), torch.full_like(eu, h), ev, ev])
            u, v = torch.cat([u, gu.reshape(-1)]), torch.cat([v, gv.reshape(-1)])
            ray, ok = self.camera_model.unproject([u, v], [float(x) for x in row[:P]])
            r2 = ray[0] * ray[0] + ray[1] * ray[1]
            ok = torch.as_tensor(ok) & torch.isfinite(r2)
            if not bool(ok.any()):
                raise _refuse(
                    "ViewCameras.reach",
                    f"{self.model} {row[:P].tolist()}",
                    "no pixel of the image lies in the camera's unprojection domain",
                    "check the camera's parameters and image size",
                )
            out[k] = float(r2[ok].max()) * (1.0 + REACH_MARGIN)
        return out[inv]

    def domain(self, hw: tuple, image_size, device="cpu") -> torch.Tensor:
        """(V, H, W) bool on `device`: the grid cells whose pixel centre ((c + 0.5)
        w / W, (r + 0.5) h / H) lies in the view's unprojection domain."""
        H, W = (int(x) for x in hw)
        uniq, inv = self._rows(image_size)
        P, dev = self.params.shape[1], torch.device(device)
        r, c = torch.meshgrid(
            torch.arange(H, dtype=torch.float64, device=dev),
            torch.arange(W, dtype=torch.float64, device=dev),
            indexing="ij",
        )
        masks = []
        for row in uniq:
            u = (c + 0.5) * float(row[P]) / W
            v = (r + 0.5) * float(row[P + 1]) / H
            ray, ok = self.camera_model.unproject([u, v], [float(x) for x in row[:P]])
            ok = torch.as_tensor(ok, device=dev) & torch.isfinite(ray[0])
            masks.append((ok & torch.isfinite(ray[1])).expand(H, W))
        return torch.stack(masks)[torch.as_tensor(inv, device=dev)]

    def caster_kind(self) -> int:
        """The fused caster's lens kind of this model (`CASTER_KINDS`); refused for a
        family the caster does not project, and for a distortion term beyond the
        kind's record (`PERSPECTIVE_DIST`), which the caster would drop."""
        fam = self.camera_model.family
        if fam not in CASTER_KINDS:
            raise _refuse(
                "dense fusion camera",
                f"{self.model} (lens family {fam})",
                "the fused caster projects the perspective family only "
                f"({', '.join(sorted(CASTER_KINDS))})",
                "fuse with a fuser of your own (run_dense_prep(fuser=...)), or refit "
                "the camera as a perspective model (SIMPLE_RADIAL, RADIAL, OPENCV)",
                code="not_built",
            )
        extra = [p for p in self.camera_model.dist if p not in PERSPECTIVE_DIST]
        if CASTER_KINDS[fam] == LENS_PERSPECTIVE and extra:
            raise _refuse(
                "dense fusion camera",
                f"{self.model} (distortion {', '.join(extra)})",
                "the fused caster projects the perspective distortion "
                f"{', '.join(PERSPECTIVE_DIST)} only",
                "fuse with a fuser of your own (run_dense_prep(fuser=...)), or refit "
                "the camera as SIMPLE_RADIAL, RADIAL or OPENCV",
                code="not_built",
            )
        return CASTER_KINDS[fam]

    def caster_lens(self, image_size, hw: tuple, device) -> Lens:
        """The fused caster's `Lens` of these cameras: the kind, per view the record
        (k1, k2, p1, p2, reach) as float32 (the distortion a member lacks at 0), the
        lift of `lift` and the cells of `domain`."""
        kind, names = self.caster_kind(), self.camera_model.params
        cols = [
            self.params[:, names.index(n)] if n in names else np.zeros(len(self))
            for n in PERSPECTIVE_DIST
        ]
        rec = np.stack([*cols, self.reach(image_size)], 1)
        dev = torch.device(device)
        values = torch.from_numpy(rec).to(dev, torch.float32).contiguous()
        return Lens(kind, values, self.lift, self.domain(hw, image_size, dev))


def check_camera(c: list, owner: str, v: int, K, camera) -> None:
    """Add a refusal where `camera` (a `ViewCameras` or None) does not hold `v` views
    or the K is not its pinhole part."""
    if camera is None:
        return
    if not isinstance(camera, ViewCameras):
        c.append(Refusal("data", f"{owner}.camera", type(camera).__name__,
              "a ViewCameras or None", "pass ViewCameras(model, params)"))  # fmt: skip
        return
    if len(camera) != v:
        c.append(Refusal("data", f"{owner}.camera", f"{len(camera)} rows",
              f"expected {v} views", "pass one row a view"))  # fmt: skip
    elif tuple(K.shape) == (v, 3, 3) and not np.array_equal(
        _host(K), camera.K().astype(_host(K).dtype)
    ):
        c.append(Refusal("data", f"{owner}.K", "differs from the camera's pinhole part",
              "K is the model's focal lengths and principal point",
              "pass K = ViewCameras.K()"))  # fmt: skip
