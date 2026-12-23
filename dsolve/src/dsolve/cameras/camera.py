# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A camera's COLMAP parameter row and additive tangent coordinates."""

from __future__ import annotations

from dataclasses import dataclass, field

from dsolve.errors import refuse_setting
from dsolve.geometry.manifolds import Manifold, VarType

from . import MODELS
from .base import CameraModel

#: (model, name) -> the parameter: COLMAP's spelling of a parameter dsolve names
#: otherwise, accepted in `Camera.free` (SIMPLE_RADIAL's distortion is "k" in COLMAP's
#: models.h, "k1" here as in RADIAL)
FREE_ALIASES = {("SIMPLE_RADIAL", "k"): "k1"}


def free_params(model: CameraModel, name: str) -> tuple:
    """Parameter indices moved by one tangent coordinate; tied f preserves the fy - fx
    offset."""
    if name in model.params:
        return (model.params.index(name),)
    if name == "f" and "fx" in model.params and "fy" in model.params:
        return (model.params.index("fx"), model.params.index("fy"))
    raise refuse_setting(
        "Camera.free",
        repr(name),
        f"{model.name} has no camera DOF {name!r} (parameters {model.params})",
        "name one of its parameters",
    )


def resolve(model) -> CameraModel:
    """The `CameraModel` `model` is, or names (a built-in model's COLMAP name,
    `MODELS`)."""
    if isinstance(model, str):
        if model not in MODELS:
            raise refuse_setting(
                "Camera",
                repr(model),
                "unknown model",
                f"choose one of {sorted(MODELS)}, or pass a CameraModel",
            )
        return MODELS[model]
    if not isinstance(model, CameraModel):
        raise refuse_setting(
            "Camera",
            repr(model),
            "neither a CameraModel nor a model name",
            f"pass a CameraModel, or a built-in model's name {sorted(MODELS)}",
        )
    if model.name in MODELS and model != MODELS[model.name]:
        raise refuse_setting(
            "Camera",
            f"a CameraModel named {model.name!r}",
            f"not the built-in {model.name}",
            "give it another name (a camera type's tag names its model)",
        )

    def owner(name):
        return next(c for c in type(model).__mro__ if name in vars(c))

    forward = owner("project")
    if not any(issubclass(owner(n), forward) for n in ("unproject", "_unproject")):
        raise refuse_setting(
            "Camera",
            model.name,
            f"{forward.__name__} overrides project and not its inverse",
            "implement unproject(uv, theta) returning (ray, valid)",
        )
    return model


@dataclass(frozen=True, init=False, slots=True)
class Camera(VarType):
    """Camera(model, free=()): a camera model -- a `CameraModel`, or a built-in model's
    COLMAP name -- and the ordered free parameter names (`FREE_ALIASES` read as the
    parameter they name: `free` holds the parameter's own name). `model` is the model's
    name (the type's tag); `camera_model` the model a factor projects through (part of
    the type's identity: two models of one name are two types)."""

    identity = "dsolve.Camera"
    camera_model: CameraModel = field(default=None, repr=False)

    def __init__(self, model, free: tuple = ()):
        m = resolve(model)
        free = tuple(FREE_ALIASES.get((m.name, name), name) for name in free)
        moved = [i for name in free for i in free_params(m, name)]
        if len(set(moved)) != len(moved):
            raise refuse_setting(
                "Camera.free",
                repr(free),
                f"they move a {m.name} parameter twice (parameters {m.params})",
                "free each parameter once",
            )
        VarType.__init__(self, "Camera", len(free), m.name, free)
        object.__setattr__(self, "camera_model", m)

    @property
    def model(self) -> str:
        return self.convention

    @property
    def free(self) -> tuple:
        return self.params

    @property
    def ops(self) -> CameraManifold:
        return _CAMERA


@dataclass(frozen=True, slots=True)
class CameraManifold(Manifold):
    """Each free coordinate adds its step to the corresponding model parameters."""

    identity = "dsolve.CameraManifold"

    def model(self, vt):
        return vt.camera_model

    def index(self, vt):
        return tuple(free_params(self.model(vt), p) for p in vt.free)

    def storage(self, vt):
        return self.model(vt).params

    def additive(self, vt):
        return self.index(vt)

    def perturb(self, vt, x, d):
        out = list(x)
        if d is not None:
            for k, idxs in enumerate(self.index(vt)):
                for i in idxs:
                    out[i] = x[i] + d[k]
        return out

    def retract(self, vt, x, d):
        return self.perturb(vt, x, d)

    def local(self, vt, x, y):
        return [y[idxs[0]] - x[idxs[0]] for idxs in self.index(vt)]

    def tangent_names(self, vt):
        return tuple(vt.free)

    def boundable(self, vt):
        """Every stored parameter (a bound on one no free parameter moves never
        projects)."""
        return tuple(range(len(self.storage(vt))))

    def step_components(self, vt):
        """Each free parameter's first stored component (its local coordinate: a tied
        focal counted once)."""
        return tuple(idxs[0] for idxs in self.index(vt))


_CAMERA = CameraManifold()
