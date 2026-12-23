# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The class products: what a class makes that reads no scene, their producers invoked
through one factory boundary (`made`), the span to which a test's meter attributes each
construction it observes at a product type's constructor.

    made(kind, producer, *args, **kwargs) -> producer(*args, **kwargs)
                the product of `kind`, its producer invoked through `construct`
                every time, before any cache or memo the producer reads. A lookup of
                a product already made does not come here: only a construction does
    construct(kind, producer, args, kwargs)
                the construction itself, the one point a test's meter replaces (to
                open and close its span). Nothing in the engine reads a count
    KINDS       every kind of span, with the producer it names

A "mixed" kind is a producer that also reads the scene, so that the class products it
makes cannot yet be told apart from the scene's: every construction in its span is
counted, an upper bound of the class work it does.
"""

from __future__ import annotations

KINDS = {
    "kernel": "a kernel's IR printed (`generator.compiled.Kernels.compile`), or its "
    "parameter names read off the print (a dry launch's, `Setup.compile`)",
    "module": "a printed kernel's module loaded, from the compile cache or built "
    "(`generator.compiled.Compiled`)",
    "registration": "a launch signature registered without a launch (an owner form, "
    "`Setup.register_owner`)",
    "mixed problem": "the IR problem of a recipe (`from_problem.to_ir`)",
    "mixed declaration": "a recipe's declaration, the store's key (`tiers.stored`)",
    "mixed lowering": "the logical plan of the problem (`plan.lower.lower`)",
    "mixed cover": "the physical plan: the covers and their runs (`plan.prepare`)",
    "mixed layout": "the registered buffers' specs (`plan.buffers.specs`)",
    "mixed setup": "a phase's structural prepare (`generator.setup.Setup`)",
    "mixed stages": "a run's stages added to its setup (`Setup.prepare`)",
}


def made(kind: str, producer, /, *args, **kwargs):
    """`producer(*args, **kwargs)`, a product of `kind` (module docstring)."""
    return construct(kind, producer, args, kwargs)


def construct(kind: str, producer, args: tuple, kwargs: dict):
    """The construction (module docstring)."""
    return producer(*args, **kwargs)
