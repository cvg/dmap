# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Graduated non-convexity for dense bundle adjustment (`dsolve.dense.GNC`)."""

from dataclasses import replace

import numpy as np
import torch
from dsolve import Phase
from dsolve.dense import GNC

__all__ = ["GNC", "gnc_preset", "warm_start"]


def gnc_preset(preset, *, include_pilot=False, **schedule):
    """`preset` under `GNC(**schedule)`, its own solve the 2 px pilot: GNC's capped
    stages from that solution, by default Cauchy 0.5 px capped at 10 px for 20
    iterations and at 5 px for 40. Each stage starts a fresh solve under the holds of
    the preset's last phase. A phase that sets GNC's "scale" or "cap" is refused. By
    default it continues a completed preset solve at its readout time: no pilot and no
    readout-time search (the second solve keeps the first's time). For a single solve
    without readout search, `include_pilot` puts the preset's own phases and
    iterations first."""
    loss, (pilot, *stages) = GNC(**schedule)
    inner = preset.phases or (Phase(preset.solver.max_num_iterations),)
    for k, ph in enumerate(inner):
        if taken := sorted(dict(ph.values).keys() & dict(pilot.values).keys()):
            raise ValueError(
                f"gnc_preset: phase {k} of preset {preset.name} sets {taken}, "
                "which GNC sets at each stage"
            )
    stages = [replace(s, hold=inner[-1].hold) for s in stages]
    if include_pilot:
        head = {**dict(inner[0].values), **dict(pilot.values)}
        phases = (replace(inner[0], values=head), *inner[1:], *stages)
    else:  # (a solve starts from the defaults: with the values the phases left)
        left = {k: v for ph in inner for k, v in ph.values}
        first = {**left, **dict(stages[0].values)}
        phases = (replace(stages[0], values=first, restart=False), *stages[1:])
    total = sum(ph.iterations for ph in phases)
    return replace(
        preset,
        loss=loss,
        phases=phases,
        solver=replace(preset.solver, max_num_iterations=total),
        rolling_shutter=None,
    )


def warm_start(d, result):
    """`d` starting at `result`'s solution: its poses, cameras, depths and scales (the
    depth prior's target stays `d`'s)."""
    v = {
        k: x.detach().double().cpu().numpy() for k, x in result.solution.values.items()
    }

    def like(old, new):
        if torch.is_tensor(old):
            return torch.as_tensor(new, dtype=old.dtype, device=old.device).reshape(
                old.shape
            )
        return np.asarray(new, dtype=old.dtype).reshape(old.shape)

    start = {
        "world_from_cam": v["pose"].reshape(-1, 12),
        "depth0": like(d.depth0, 1.0 / v["depth"]),
    }
    if "camera" in v:
        params = like(d.cameras.params, v["camera"])
        start["cameras"] = replace(d.cameras, params=params)
    if "log_scale" in v:  # (no start given: the solved float64 vector, one per view)
        old, new = d.log_scale0, v["log_scale"]
        start["log_scale0"] = new.reshape(-1) if old is None else like(old, new)
    return replace(d, pixel_rc=d._stored_rc, **start)
