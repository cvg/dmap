# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Factor evaluation and product choices shared by the generated classes.

costs(setup, node)    prepare the per-factor cost kernels and their shared buffer
merit(work, node)     run those kernels and add their sum to the candidate merit
"""

from . import kernels as K
from .choices import Choices

HOST, LANES, COSTS = ("host",), ("backsub",), ("evaluate",)


def pivotless(setup, node) -> bool:
    """Whether the phase's eliminations hold no factor of the Evaluate `node` (a setup
    that is told of none: its factors are its own)."""
    held = {f for lin in setup.eliminations for f in lin.factors}
    read = {getattr(f, "first", f) for f in node.factors}  # (a `FoldPair`'s)
    return bool(held) and not held & read


def owned(setup, node) -> bool:
    """Whether the merit `node` walks the owners of the class's own elimination."""
    opt = setup.choices
    if not opt.merit.owner and opt.schur.products in ("mapped", "destination"):
        return False
    return not pivotless(setup, node)


def reads64(setup, node):
    """The record a general merit kernel of `node` is made under: the class's, but for
    the rows without a pivot, which are as few as their unknowns and share no register
    with a match, its general one (fp64, no hoist), as their linearization's
    (`retained.observations`)."""
    return Choices() if pivotless(setup, node) else setup.choices


def costs(setup, node):
    """((kernel, its costs' first entry, observations, entries) a factor, the costs):
    an entry a lane, or (`fold.block_costs` under fp32 partials) a program."""
    opt, out, at = reads64(setup, node), [], 0
    B, merit = setup.choices.fold.block, opt.operation("merit")
    for k, f in enumerate(node.factors):
        fixed = (
            None
            if node.fixed[k] is None
            else tuple(g.buffer.block[0] for g in node.fixed[k])
        )
        fn = setup.built(
            "evaluate",
            K.observation,
            f,
            (),
            None,
            True,
            fixed,
            lower_reads=opt.fold.lower_reads,
            arithmetic=opt.observation_dtype,
            storage=opt.partial_dtype,
            precision_boundaries=opt.precision_boundaries,
            stored=node.stored[k] if opt.fold.hoists else (),
            precision=merit,
            identity_reads=opt.fold.live_reads,
            **setup.gathered(),
        )
        n = setup.env.size(f.space)
        blocks = opt.fold.block_costs and merit.partial == "f32"
        size = (n + B - 1) // B if blocks else n
        out.append((fn, at, n, size))
        setup.narrow(node, k, out[-1][:1])
        at += size
    return out, setup.own("Cost", (at,), HOST, COSTS)


def merit(work, node):
    setup, opt = work.setup, reads64(work.setup, node)
    kernels, cost = setup.made[node]
    B = setup.choices.fold.block

    def run(bufs, env):
        if opt.operation("merit").partial == "f32":
            cost.zero_()
        for k, (fn, at, n, size) in enumerate(kernels):
            stored = node.stored[k] if opt.fold.hoists else ()
            live = setup.choices.fold.live_reads
            live = set(fn.fn.arg_names) if live else None
            args = work.inputs(node.gathers[k], node.fixed[k], bufs, env, stored, live)
            args |= dict(N=n, B=B, Cost=cost[at : at + size])
            work.kernel(fn, ((n + B - 1) // B,), **args)
        bufs[node.merit] += 0.5 * bufs.number(cost.sum())

    return run
