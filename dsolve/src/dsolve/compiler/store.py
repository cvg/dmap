# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A generic pointwise transform at a producer's fp32 (x, y, probability) store.

The caller supplies three expression roots over x, y, q. No recipe policy lives
here. CPU evaluation and generated stores interpret the same roots.
"""

import shutil
import tempfile
import weakref
from collections import OrderedDict

import torch

from ..expr import evaluate
from dsolve.compiler.kernel.backend import get_backend
from dsolve.compiler.kernel.build import Def, arange, program_id, sym
from dsolve.compiler.kernel.cache import CompileCache
from dsolve.compiler.kernel.ir import InBind as Bind
from .pointwise import builder, finish, launch


def source(roots, disabled=frozenset()):
    types = {p: "*f32" for p in ("F", "Q", "W", "C")}
    types.update(dict.fromkeys(("N", "H", "WIDTH", "S0", "S1", "S2", "S3"), "i32"))
    kb = builder("_store", types)
    i, h, w = sym("i"), sym("H"), sym("WIDTH")
    at = i // (h * w) * sym("S0") + i // w % h * sym("S1") + i % w * sym("S2")
    kb.bind(
        {
            "x": Bind.load(sym("F") + at, "m"),
            "y": Bind.load(sym("F") + at + sym("S3"), "m"),
            "q": Bind.load(sym("Q") + i, "m"),
        }
    )
    blocks = [
        kb.prologue(
            [
                Def("i", program_id() * sym("BLOCK") + arange(0, sym("BLOCK"))),
                Def("m", i < sym("N")),
            ]
        ),
        kb.section(
            "store",
            [
                kb.store(p, r)
                for p, r in zip(
                    (sym("W") + 2 * i, sym("W") + 2 * i + 1, sym("C") + i), roots
                )
            ],
        ),
    ]
    return get_backend().module(
        {"role": "producer store"},
        get_backend().source(finish(kb, blocks, ("W", "C"), ("N",)), disabled),
    )


#: the transforms by key and the stores' compile caches by backend, the newest
#: `MEMO_CAP` of each (as `runtime.compile_key.MEMO_CAP`, whose `clear` drops them)
MEMO_CAP = 64
_TRANSFORMS: OrderedDict = OrderedDict()
_CACHES: OrderedDict = OrderedDict()


def _memo(memo: OrderedDict, k, make):
    v = memo.get(k)
    if v is None:
        v = memo[k] = make()
        while len(memo) > MEMO_CAP:
            memo.popitem(last=False)
    memo.move_to_end(k)
    return v


def _cache(backend) -> CompileCache:
    """The `CompileCache` of the stores `backend` loads, on a directory of its own
    removed with it: a module is served to the backend that loaded it, for the target
    and context it was admitted for (`CompileCache.module`)."""

    def make():
        directory = tempfile.mkdtemp(prefix="dsolve-store-")
        cache = CompileCache(directory)
        weakref.finalize(cache, shutil.rmtree, directory, True)
        return cache

    return _memo(_CACHES, backend, make)


def clear() -> None:
    """Drops the transforms and the stores' caches (`runtime.compile_key.clear`)."""
    _TRANSFORMS.clear()
    _CACHES.clear()


class StoreTransform:
    """`transform(field, probability, warp, certainty)` writes caller-owned outputs.
    Field is strided (E,H,W,>=2); probability and both outputs are contiguous fp32.
    The probability has already been produced by the producer's sigmoid. A CPU call
    evaluates the roots' expression graph. A device call launches their `_store`
    kernel, which the backend's compile cache loads at its first store on a target.
    """

    def __init__(self, roots):
        self.roots = tuple(roots)

    @classmethod
    def shared(cls, make, *values) -> "StoreTransform":
        """The transform of the roots `make(*values)` builds, one a (`make`, `values`)
        while the memo holds it. `values` are plain scalars, the caller's snapshot,
        never objects whose value may change after the lookup."""
        return _memo(_TRANSFORMS, (make, *values), lambda: cls(make(*values)))

    def __call__(self, field, probability, warp, certainty):
        for name, value in (
            ("field", field),
            ("probability", probability),
            ("warp", warp),
            ("certainty", certainty),
        ):
            if value.dtype != torch.float32:
                raise TypeError(
                    f"StoreTransform.{name}: expected float32, got {value.dtype}"
                )
        if field.device.type == "cpu":
            x, y, q = evaluate(
                self.roots,
                {
                    "x": field[..., 0],
                    "y": field[..., 1],
                    "q": probability[..., 0],
                },
            )
            warp[..., 0].copy_(x)
            warp[..., 1].copy_(y)
            certainty[..., 0].copy_(q)
            return
        kernel = (
            _cache(get_backend())
            .module("store", self.roots, lambda d: source(self.roots, d))
            ._store
        )
        n = probability.numel()
        if n:
            launch(
                kernel,
                (n + 255) // 256,
                dict(
                    F=field,
                    Q=probability.contiguous(),
                    W=warp,
                    C=certainty,
                    N=n,
                    H=field.shape[1],
                    WIDTH=field.shape[2],
                    **dict(zip(("S0", "S1", "S2", "S3"), field.stride())),
                    BLOCK=256,
                ),
            )
