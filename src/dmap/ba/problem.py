# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The dense bundle adjustment of a preset: its problem (`dense_ba`), and its solves.

`DenseSolver(preset)` compiles the preset's problem once, at its first scene, and solves
any number of scenes. A preset with a rolling-shutter search solves one candidate per
readout time from the same initial values and keeps the lowest final cost. `adjust`
solves one scene.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

import dsolve
from dsolve import dense

from .inputs import DenseInputs, RollingShutterWarp, StoreRows
from .presets import DensePreset, RollingShutterSearch
from .presets import preset as named_preset


def dense_ba(d: DenseInputs, preset: DensePreset | str) -> dsolve.Problem:
    """The dense bundle adjustment of `d` with `preset`'s settings."""
    p = named_preset(preset) if isinstance(preset, str) else preset
    return dense.problem(d, p)


@dataclass(frozen=True)
class DenseResult:
    """`solution` of the chosen candidate; `tau`: its readout time (None without the
    search); `candidates`: ((tau, final cost), ...) in the order solved; `problem`: the
    problem solved (its weight terms: `dense.view_weight`)."""

    solution: dsolve.Solution
    tau: float | None = None
    candidates: tuple = ()
    problem: dsolve.Problem | None = None


class DenseSolver:
    """The dense BA of `preset` on `device` (module docstring). A preset that holds the
    cameras also gives the landmarks' statistics (`solution.statistics`)."""

    def __init__(self, preset: DensePreset | str, *, device="cuda"):
        self.preset = named_preset(preset) if isinstance(preset, str) else preset
        self.device = device
        self._compiled = None
        self._sourced = None  # (the problem declared without its rows: `_by_source`)

    def prepare(self, d: DenseInputs, *, donate=False) -> dsolve.Scene:
        """`d` on the device, ready to solve. `donate`: its tensors are the solver's
        from here on."""
        return self._prepare(dense_ba(d, self.preset), donate)

    def _prepare(self, pb: dsolve.Problem, donate: bool) -> dsolve.Scene:
        if self._compiled is None:
            self._compiled = dsolve.compile(
                pb, device=self.device, statistics=self.preset.hold_poses_and_cameras
            )
        return self._compiled.prepare(pb, donate=donate)

    def solve(
        self, d: DenseInputs, *, donate=False, tau=None, rows=None
    ) -> DenseResult:
        """Solve `d`, over the readout times where the preset searches them, or at the
        readout time `tau` (s). `rows`: the observation rows of a `d` built
        without them (`front_end_rows`), loaded a view at a time into the scene, a
        donated one. A donation by source consumes the landmark arrays too.
        The camera and pose metadata remain available for output."""
        search = self.preset.rolling_shutter
        if rows is not None:
            if _rows(d) or search is not None or tau is not None:
                raise ValueError(
                    "rows by view: a scene built without its rows, solved at no "
                    "readout time"
                )
            return self._by_source(d, rows)
        if search is None and tau is None and donate and _rows(d):
            return self._by_source(d)
        if search is None and tau is None:
            pb = dense_ba(d, self.preset)
            with self._prepare(pb, donate) as scene:
                return DenseResult(scene.solve(), problem=pb)
        if d.rs_omega is None:
            raise ValueError(
                f"preset {self.preset.name}: a readout time needs DenseInputs.rs_omega"
            )
        solved, pb = [], dense_ba(d, self.preset)
        with self._prepare(pb, False) as scene:
            warp = RollingShutterWarp(
                d, self.device, scene.placed_dtype("reproj", "uv")
            )

            def cost(tau: float) -> float:
                pixel, uv = warp(tau)
                scene.load({"data": {("depth", "pixel"): pixel, ("reproj", "uv"): uv}})
                solution = scene.solve()
                solved.append((float(solution.summary.final_cost), tau, solution))
                return solved[-1][0]

            if tau is None:
                walk(search, cost)
            else:
                cost(tau)
        _, tau, best = min(solved, key=lambda s: s[0])
        return DenseResult(best, tau, tuple((t, c) for c, t, _ in solved), pb)

    def _by_source(self, d: DenseInputs, rows=None) -> DenseResult:
        """A donated scene's solve: the problem declared without its rows, and the
        rows loaded by view (`Scene.load(sources=...)`) once the scene is prepared:
        the device holds them once, in the scene's own storage, and the scene's
        admission counts them. Without `rows` (`solve`'s), `d`'s rows (`match_uv`,
        `certainty`) taken to the host and dropped from `d` (donated: the solver's
        from here on), then loaded from the host."""
        if rows is None:
            rows = _host_rows(d)
            if torch.device(self.device).type == "cuda":
                torch.cuda.empty_cache()
        pb = dense_ba(replace(d, pixel_rc=d._stored_rc), self.preset)
        # The declaration holds the target and pixels it uses and has formed
        # the inverse start and scaled weights. Release their raw inputs now.
        for name in d.landmark_fields:
            object.__setattr__(d, name, None)
        if self._sourced is None:
            stats = self.preset.hold_poses_and_cameras
            self._sourced = dsolve.compile(pb, device=self.device, statistics=stats)
        # Allocate while the preparation still holds the symbolic operation keys.
        # Only the contents of the observation rows arrive later.
        with self._sourced.prepare(pb, donate=True) as scene:
            scene.load(sources=view_spans(rows, self.device))
            del rows
            return DenseResult(scene.solve(), problem=pb)


def view_spans(rows, device):
    """`Scene.load`'s sources of the rows by view (`front_end_rows`): each view's
    (view, {"data": its match_uv, "weights": its certainty}) on `device`."""
    source = rows.blocks if isinstance(rows, StoreRows) else iter(rows)
    try:
        for v, uv, q in source:
            data = {("reproj", "uv"): uv.to(device)}
            weights = {("reproj", 0): q.to(device)}
            yield v, {"data": data, "weights": weights}
            del data, weights, uv, q
    finally:
        if hasattr(source, "close"):
            source.close()


def _host_rows(d):
    """`d`'s rows by view (`view_spans`'s), taken to the host and dropped from `d`
    (the device's copies go with them)."""
    uv = torch.as_tensor(d.match_uv).detach().to("cpu", torch.float64)
    q = torch.as_tensor(d.certainty).detach().to("cpu", torch.float32)
    counts = np.asarray(d.edges_per_view()) * np.asarray(d.pixels_per_view())
    for name in ("match_uv", "certainty"):
        object.__setattr__(d, name, None)
    ends = np.cumsum(counts).tolist()

    def views():
        for v, (k, e) in enumerate(zip(counts.tolist(), ends)):
            if k:
                yield v, uv[e - k : e], q[e - k : e]

    return views()


def _rows(d) -> bool:
    """Whether `d` holds its rows (a scene declared without them loads its own)."""
    rows = d.match_uv, d.certainty  # (a placeholder `Rows` where they come by view)
    return all(torch.is_tensor(x) or isinstance(x, np.ndarray) for x in rows)


def adjust(d: DenseInputs, *, preset: DensePreset | str, device="cuda") -> DenseResult:
    """Solve one scene `d` with `preset`. Each call compiles the preset's class, which
    a `DenseSolver` does once for all its scenes."""
    return DenseSolver(preset, device=device).solve(d)


def walk(rs: RollingShutterSearch, run) -> None:
    """The readout-time walk: solves taus[0] and taus[1]; if taus[1] is better, steps up
    by `step` while the final cost keeps falling, never beyond `max_tau`."""
    candidates = iter(rs.candidates())
    first, last = run(next(candidates)), run(next(candidates))
    if last < first:
        for tau in candidates:
            prev, last = last, run(tau)
            if last >= prev:
                break
