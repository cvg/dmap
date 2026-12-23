# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The public lifetime of a compiled class and one of its scenes."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import torch

from dsolve import Problem, Refusal, Refused, Solution
from dsolve.compiler.declaration import declare
from dsolve.compiler.registry import described
from dsolve.compiler.plan.schedule import Schedule, Storage
from dsolve.compiler.plan.select import Hints
from dsolve.runtime import compiled_class as tiers
from dsolve.runtime.prepared import Params, Prepared
from dsolve.solver import TrustRegion

from .support import check


@dataclass(frozen=True)
class Scene:
    """A prepared scene. Each solve starts from the last loaded values."""

    _prepared: Prepared
    _statistics: bool

    def load(self, values: dict | None = None, *, donate=False, sources=None) -> None:
        """Replace named rows, keeping omitted values across solves.

        You can overwrite the buffers after load unless you pass donate=True
        to this call, which gives the scene exclusive use of them.

        For dense problems, "initial" maps each key below to starting rows.
        The same keys index the solution in the same units.

        * "pose" holds world-from-camera rotations and centres in scene units.
        * "camera" holds model parameters in COLMAP order (focal lengths and
          principal points in pixels, distortion coefficients dimensionless).
        * "log_scale" holds dimensionless natural log scales with a depth prior.
        * "depth" holds inverse depth in reciprocal scene units (1 / depth0).

        These inputs have no solution keys. Under "data", ("depth", "pixel")
        and ("reproj", "uv") take host and target pixels (x, y), and
        ("depth_prior", "target") takes depth in scene units. Under "weights",
        ("reproj", 0) takes dimensionless certainty and ("depth_prior", 0)
        takes the combined dimensionless weight prior.weight * depth_conf.

        A problem declared without rows (`dense.Inputs(match_uv=None,
        certainty=None)`) takes them once from `sources`, (host, values) pairs in
        increasing view order, the values keyed as above. A load from sources takes
        no `values` and no `donate` (refused by name before any is read).
        """
        if sources is not None:  # (values or donate with them: refused by name)
            return self._prepared.load(values, donate=donate or None, sources=sources)
        self._prepared.load(values, donate=donate)

    @property
    def required_bytes(self) -> int:
        """Device bytes the scene holds, known before `allocate()`."""
        return self._prepared.required_bytes

    def allocate(self) -> None:
        """Allocate a scene prepared with allocate=False."""
        self._prepared.allocate()

    def placed_dtype(self, family: str, name: str) -> torch.dtype:
        """Return the storage dtype for a data key such as ("reproj", "uv")."""
        return self._prepared.placed_dtype(family, name)

    def solve(
        self, *, solver: TrustRegion | None = None, values: dict | None = None
    ) -> Solution:
        """Solve from loaded rows. Without phases you may reduce the iteration cap.
        `values` sets run-time loss values by name, such as {"scale": 0.5}.
        For cuDSS, solve on the CUDA stream used to prepare the scene."""
        params = Params(solver=solver, statistics=self._statistics, values=values)
        return self._prepared.solve(params)

    def explain(self) -> str:
        """Which kernels serve this scene and how its camera system is solved, and each
        storage tried when the scene did not fit the card as compiled."""
        p = self._prepared
        runs = (r for c in p.physical.covers for x in c.values() for r in x)
        kind = described((r.implementation for r in runs), p.device)
        form = p.physical.reduced.value.replace("block_csr", "sparse")
        why = (p.stages.resolved or {}).get("reduced_reason") if p.stages else None
        return "\n".join(
            (
                f"class: {kind}",
                f"camera system: {form}, {p.statistics['columns']} unknowns"
                + (f" ({why})" if why else ""),
                *(f"storage ladder: {s}" for s in p.ladder),
            )
        )

    def residuals(self, solution: Solution, factor: str, *, fields=None):
        """Device residuals of one factor at `solution`, under the loss values its last
        phase ran (a later solve with other `values` changes none of its costs).
        Compile with residuals=True on CUDA."""
        ran = solution.provenance.loss_values
        rows = self._prepared.residuals(
            solution.values,
            factor=factor,
            fields=fields,
            loss=ran[-1] if ran else None,
        )
        return next(iter(rows.values()))

    def close(self) -> None:
        """Release the scene's buffers. Returned solutions remain valid."""
        self._prepared.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@dataclass(frozen=True)
class Compiled:
    """Kernels for one problem declaration on one device."""

    _class: tiers.Class

    def prepare(self, problem: Problem, *, donate=False, allocate=True) -> Scene:
        """Bind a scene of this declaration. Donate only this problem's arrays.
        With allocate=False the scene allocates at `allocate()` or a source load."""
        arrays = "donated" if donate else "owned"
        return self._prepare(problem, arrays, allocate)

    def _prepare(self, problem, arrays, allocate=True):
        prepared = self._class.prepare(problem, arrays=arrays, allocate=allocate)
        return Scene(prepared, self._class.declaration.statistics)


def _once(problem: Problem) -> Problem:
    """`problem` over the same arrays, a phase ended by its first lower cost."""
    out = copy.copy(problem)
    out.solver = replace(problem.solver, function_tolerance=1.0)
    return out


#: `compile`'s camera systems: the storage of the reduced system each asks
CAMERA_SYSTEMS = {"auto": "auto", "dense": None, "sparse": "block_csr"}


def compile(
    problem: Problem,
    *,
    device="cuda",
    statistics=False,
    residuals=False,
    camera_system="auto",
    workspace_bytes=None,
) -> Compiled:
    """Build the generated class on CUDA or use the torch implementation on CPU.
    `camera_system`: "auto" picks the dense or the sparse form for each scene,
    "dense" and "sparse" force one (sparse: CUDA with cuDSS). `residuals`: the
    scenes read their device residuals (`Scene.residuals`). `workspace_bytes`: the
    device bytes the camera system's assembly may hold at once, its rows then made
    window by window. A number fixes the budget. With None and "auto" the sparse
    form can use windows even when the whole assembly fits. If the chosen storage
    exceeds the card's capacity, `Scene.explain` names the fallback steps tried."""
    cuda = torch.device(device).type == "cuda"
    if camera_system not in CAMERA_SYSTEMS or (camera_system == "sparse" and not cuda):
        why = (
            "no such camera system"
            if camera_system not in CAMERA_SYSTEMS
            else ("the sparse camera system runs on CUDA only")
        )
        change = f"pass one of {sorted(CAMERA_SYSTEMS)}, 'sparse' on CUDA"
        what = repr(camera_system)
        raise Refused([Refusal("setting", "compile camera_system", what, why, change)])
    if not cuda and problem.solver.scope != "global":
        why = "a trust region per landmark runs on CUDA only"
        change = "leave TrustRegion.scope 'global' on the CPU"
        scope = repr(problem.solver.scope)
        raise Refused([Refusal("not_built", "TrustRegion.scope", scope, why, change)])
    if workspace_bytes is not None and (
        isinstance(workspace_bytes, bool)
        or not isinstance(workspace_bytes, int)
        or workspace_bytes <= 0
    ):
        why, change = "not a positive number of bytes", "pass a positive int, or None"
        what = repr(workspace_bytes)
        at = ("setting", "compile workspace_bytes", what, why, change)
        raise Refused([Refusal(*at)])
    declaration = declare(problem, statistics=statistics, residuals=residuals)
    check(declaration.problem)
    if not cuda:
        # The torch executor has no generated kernels to warm on formal scenes.
        declaration = replace(declaration, members=None)
    elif scenes := (getattr(declaration.members, "make", None) or list)():
        # Each camera system learns its own members from the same formal scenes.
        # Keep both index widths in one store entry. Bind chooses between them.
        fresh = lambda: [(member.fresh(), scene) for member, scene in scenes]
        # The store reads the recipe's source. The declaration's bound
        # factory would keep the first scene alive for a later window class.
        fresh.__wrapped__ = getattr(problem, "_members", declaration.members).make
        declaration = replace(
            declaration, members=replace(declaration.members, make=fresh, eager=True)
        )
    else:
        # No recipe states this declaration's scenes: the problem is its own.
        declaration = replace(declaration, formal=(_once(problem),))
    reduced = CAMERA_SYSTEMS[camera_system]
    storage = Storage(reduced=reduced, workspace_bytes=workspace_bytes)
    hints = Hints(schedule=Schedule(storage=storage)) if cuda else None
    return Compiled(tiers.compile(declaration, hints, device, generated_only=cuda))


def solve(
    problem: Problem, *, device="cuda", donate=False, statistics=False
) -> Solution:
    """Compile, prepare, solve and close a single scene."""
    compiled = compile(problem, device=device, statistics=statistics)
    arrays = "donated_once" if donate else "owned"
    with compiled._prepare(problem, arrays) as scene:
        return scene.solve()
