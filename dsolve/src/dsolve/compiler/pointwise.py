# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Build and launch a single BLOCK-wide kernel over a grid of rows."""

from dsolve.compiler.kernel.backend import fixed_options, get_backend
from dsolve.compiler.kernel.build import Contract, KernelBuilder

NUM_WARPS = 4


def builder(name: str, types: dict) -> KernelBuilder:
    """A builder whose vocabulary is `types`' parameters, then the constexpr BLOCK."""
    vocab = [(n, None, None) for n in types] + [("BLOCK", "constexpr", None)]
    return KernelBuilder(name, vocab, types=types)


def finish(kb, blocks: list, outputs: tuple, nospec: tuple = ()):
    """`kb`'s kernel IR of `blocks`: it writes `outputs`, its signature what it reads,
    nothing hoisted, the `nospec` integers not specialized."""
    return kb.kernel(
        blocks,
        contract=Contract(outputs, ("BLOCK",)),
        params_from_reads=True,
        hoist_ops=(),
        hoist_uniform=False,
        do_not_specialize=nospec,
    )


def launch(k, grid: int, args: dict, **knobs) -> None:
    """`k` on `grid` programs, its arguments by name from `args`; `knobs` over
    NUM_WARPS warps with fp contraction off."""
    knobs = {
        **fixed_options(knobs.pop("num_warps", NUM_WARPS)),
        "enable_fp_fusion": False,
    } | knobs
    get_backend().launch(k, (grid,), **{a: args[a] for a in k.arg_names}, **knobs)
