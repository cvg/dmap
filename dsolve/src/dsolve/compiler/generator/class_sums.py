# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Class-local typed sums, followed by an exact fp64 merge into the reduced system.

The fold's and the walk's destinations are global. A class-scoped operation's kernel
takes a typed address rewrite (`scoped`): each class sums into its own square, and the
generated merge (`merge_ir`) adds the squares into the reduced system. All factor and
Schur arithmetic is the general kernels'.

`merge_ir(keys, lower)`: `lower` adds the squares into the lower entries of a
block-sparse system (`destination`), an entry off the diagonal by its half.
"""

from __future__ import annotations

import numpy as np

from dsolve.compiler.kernel import ir as K
from dsolve.compiler.kernel.passes import WRITES

from . import destination as D
from .kernels import Gen


def single(fold, col):
    """Inverse of slot zero, or None unless every writer agrees in its class.

    Check all retained columns of every signature, including repeated classes.
    A class without writers has no merge destination. Keep the full square for
    an absent or unproved placement.
    """
    source = fold["rowclass"]
    place = fold["place"][:, : fold.get("kept")]
    if not place.size or (place < 0).any() or (place >= col.shape[1]).any():
        return None
    position = np.full(len(col), -1, np.int64)
    position[source] = place[:, 0]
    if not (position[source, None] == place).all():
        return None
    actual = col[source[:, None], place]
    if (actual < 0).any() or not np.array_equal(
        actual, fold["dcol"][:, : place.shape[1]]
    ):
        return None
    return position


def scoped(ir, index32=False):
    ir.vocab.append(("Source", None, None))
    ir.param_types["Source"] = "*i64"
    owner = K.load(K.sym("Source") + K.sym("cls"))
    if index32:
        owner = owner.to("i32")
    if "OwnerObs" not in ir.param_types:
        ir.blocks[0].body.append(K.Layout(K.Def("owner", owner)))
        owner = K.sym("owner")
    # (every write of the kernel, the verifier's `WRITES`: a tile's or a scalar
    # dot's, each into its class's square)
    for effect in K.walk(ir.blocks):
        at = WRITES.get(type(effect))
        ptr = at and getattr(effect, at[0])
        dst = ptr.name if isinstance(ptr, K.Var) else None
        dst = K.pointer_base(ptr, ir.types) if isinstance(ptr, K.Val) else dst
        if dst in ("S", "Raw", "Diag", "V"):
            stride = K.sym("R") * K.sym("R") if dst == "S" else K.sym("R")
            setattr(effect, at[-1], getattr(effect, at[-1]) + owner * stride)
    return ir


def merge_ir(keys, lower=False, combined=False, shared="f32", wide=False):
    z = Gen(
        "gen_class_merge" if shared == "f32" else "gen_class_merge_" + shared,
        dict(S="*f64", PartS="*" + shared, Col="*i64", N="i32", R="i32", Q="i32")
        | (D.PARAMS if lower else {})
        | (dict(SchurS="*f32") if combined else {})
        | {p: t for k in keys for p, t in ((k, "*f64"), ("Part_" + k, "*" + shared))},
        ("B",),
    )
    z.lanes(wide=wide)
    o, Q = K.sym("o"), K.sym("Q")
    row = o // Q
    col = o % Q
    z.pre += [
        K.Def("ca", K.load(K.sym("Col") + row, K.sym("m"), -1)),
        K.Def("cb", K.load(K.sym("Col") + row // Q * Q + col, K.sym("m"), -1)),
        K.Def("matrix", K.sym("m") & (K.sym("ca") >= 0) & (K.sym("cb") >= 0)),
        K.Def("vector", K.sym("m") & (K.sym("ca") >= 0) & K.eq(col, 0)),
    ]
    ca, cb, value = K.sym("ca"), K.sym("cb"), z.read("h", "PartS", o)
    if combined:
        value = value + z.read("schur", "SchurS", o)
    at = ca * K.sym("R") + cb
    if lower:
        at = D.address(row // Q, row % Q, col, ca, cb, Q, K.sym("matrix"))
        z.pre.append(K.Def("half", K.where(K.eq(ca, cb), 1.0, 0.5).to("f64")))
        value = value * z.var("half")
    z.put("S", at, value, "matrix", atomic=True)
    for k in keys:
        z.put(k, K.sym("ca"), z.read("v_" + k, "Part_" + k, row), "vector", atomic=True)
    return z.finish()
